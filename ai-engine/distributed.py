"""Coordinator and shared linear model for pull-based distributed training."""
import hashlib
import json
import os
import threading
import time
from datetime import datetime, timezone

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

FEATURES = 512
INTENT_CLASSES = np.arange(16)
DECISION_CLASSES = np.array(['clarify', 'handoff', 'self'])
VECTOR = HashingVectorizer(n_features=FEATURES, analyzer='char_wb', ngram_range=(2, 4), alternate_sign=False, norm='l2')


def blank():
    models = []
    x = VECTOR.transform(['пример'])
    for classes in (INTENT_CLASSES, DECISION_CLASSES):
        model = SGDClassifier(loss='log_loss', penalty='l2', alpha=0.0001, random_state=42)
        model.partial_fit(x, [classes[0]], classes=classes)
        model.coef_[:] = 0
        model.intercept_[:] = 0
        models.append(model)
    return models


def state(models):
    return [{'coef': m.coef_.tolist(), 'intercept': m.intercept_.tolist()} for m in models]


def load_state(models, values):
    for model, value in zip(models, values):
        coef = np.asarray(value['coef'], dtype=np.float64)
        intercept = np.asarray(value['intercept'], dtype=np.float64)
        if coef.shape != model.coef_.shape or intercept.shape != model.intercept_.shape or not np.isfinite(coef).all() or not np.isfinite(intercept).all():
            raise ValueError('invalid weights')
        model.coef_[:] = coef
        model.intercept_[:] = intercept


def train_shard(samples, initial, epochs=3):
    models = blank()
    load_state(models, initial)
    x = VECTOR.transform([s['text'] for s in samples])
    started = time.monotonic()
    for _ in range(epochs):
        for model, key in zip(models, ('intent_id', 'decision')):
            model.partial_fit(x, [s[key] for s in samples])
    return {'weights': state(models), 'sampleCount': len(samples), 'durationSeconds': round(time.monotonic() - started, 3)}


class DistributedClassifier:
    def __init__(self, weights, policy, intents):
        self.models = blank()
        load_state(self.models, weights)
        self.policy = policy
        self.intents = intents

    def predict(self, texts):
        if not texts: return []
        x = VECTOR.transform(texts)
        probs = self.models[0].predict_proba(x)
        decisions = self.models[1].predict(x)
        out = []
        for text, row, decision in zip(texts, probs, decisions):
            order = row.argsort()[::-1]
            intent = int(order[0])
            out.append({'intentId': intent, 'decision': self.policy(intent, text, str(decision)),
                        'confidence': int(round(float(row[order[0]]) * 100)),
                        'top3': [{'intentId': int(i), 'name': self.intents[int(i)], 'score': round(float(row[i]), 3)} for i in order[:3]]})
        return out


class Coordinator:
    def __init__(self, engine):
        self.engine = engine
        self.lock = threading.RLock()
        self.jobs = {}
        self.workers = {}
        self.round = None
        self.last_check = 0
        self.lease_seconds = max(30, int(os.getenv('ENGINE_JOB_LEASE_SECONDS', '180')))

    def prepare(self):
        if time.monotonic() - self.last_check < self.engine.INTERVAL: return
        self.last_check = time.monotonic()
        e = self.engine
        if not e.DB_PATH.exists(): return
        with e.connect() as con:
            e.init_tables(con)
            cards = e.read_cards(con)
            if not cards: return
            mark = e.fingerprint(cards)
            previous = con.execute('SELECT fingerprint FROM model_runs ORDER BY created_at DESC LIMIT 1').fetchone()
        with self.lock:
            if self.round or (previous and previous['fingerprint'] == mark): return
            confirmed = [c for c in cards if c['label'] is not None and not c['holdout']]
            samples = e.SEEDS + [{'text': c['body'], 'intent_id': c['label'][0], 'decision': c['label'][1]} for c in confirmed]
            active = [w for w in self.workers.values() if time.time() - w['seen'] < 120]
            count = max(1, min(len(samples), max(4, len(active))))
            shards = [[] for _ in range(count)]
            for sample in samples:
                key = hashlib.sha256(sample['text'].encode()).digest()
                shards[int.from_bytes(key[:4], 'big') % count].append(sample)
            shards = [s for s in shards if s]
            initial = state(blank())
            self.round = {'fingerprint': mark, 'cards': cards, 'trainCount': len(confirmed), 'initial': initial,
                          'started': e.now(), 'status': 'training'}
            self.jobs = {}
            for i, shard in enumerate(shards):
                job_id = mark[:12] + '-' + str(i)
                self.jobs[job_id] = {'id': job_id, 'status': 'pending', 'samples': shard, 'attempts': 0,
                                     'worker': None, 'leaseUntil': 0, 'result': None}

    def claim(self, worker_id):
        with self.lock:
            self.workers[worker_id] = {'seen': time.time(), 'status': 'online'}
        self.prepare()
        with self.lock:
            for job in self.jobs.values():
                if job['status'] == 'pending' or (job['status'] == 'running' and job['leaseUntil'] < time.time()):
                    job.update(status='running', worker=worker_id, leaseUntil=time.time() + self.lease_seconds,
                               attempts=job['attempts'] + 1, started=time.time())
                    return {'jobId': job['id'], 'attempt': job['attempts'], 'samples': job['samples'],
                            'initialWeights': self.round['initial'], 'epochs': 3}
        return None

    def complete(self, worker_id, data):
        with self.lock:
            job = self.jobs.get(data.get('jobId'))
            if not job or job['worker'] != worker_id or job['status'] != 'running' or job['attempts'] != data.get('attempt') or job['leaseUntil'] < time.time():
                raise ValueError('stale or unknown job')
            if data.get('sampleCount') != len(job['samples']): raise ValueError('sample count mismatch')
            models = blank()
            load_state(models, data['weights'])
            job.update(status='done', result=state(models), duration=data.get('durationSeconds'), completed=time.time())
            self.workers[worker_id] = {'seen': time.time(), 'status': 'online'}
            ready = all(j['status'] == 'done' for j in self.jobs.values())
        if ready: self.aggregate()

    def aggregate(self):
        e = self.engine
        with self.lock:
            if not self.round or self.round['status'] != 'training' or not all(j['status'] == 'done' for j in self.jobs.values()): return
            self.round['status'] = 'aggregating'
            jobs = list(self.jobs.values())
            round_data = self.round
        try:
            total = sum(len(j['samples']) for j in jobs)
            combined = []
            for index in range(2):
                combined.append({key: (sum(np.asarray(j['result'][index][key]) * len(j['samples']) for j in jobs) / total).tolist()
                                 for key in ('coef', 'intercept')})
            model = DistributedClassifier(combined, e.policy_decision, e.INTENTS)
            cards = round_data['cards']
            results = model.predict([c['body'] for c in cards])
            version = 'd' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + '-' + round_data['fingerprint'][:8]
            validation = [c for c in cards if c['label'] and c['holdout']]
            by_id = {c['id']: r for c, r in zip(cards, results)}
            truth = [c['label'][0] for c in validation]
            macro_f1, accuracy = e.metric(truth, [by_id[c['id']]['intentId'] for c in validation])
            decision_accuracy = float(np.mean([by_id[c['id']]['decision'] == c['label'][1] for c in validation])) if validation else None
            import joblib
            temporary = e.MODEL_PATH.with_name(e.MODEL_PATH.name + '.tmp')
            e.MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump({'model': model, 'version': version}, temporary)
            with e.connect() as con:
                e.init_tables(con)
                previous = con.execute('SELECT version FROM model_runs ORDER BY created_at DESC LIMIT 1').fetchone()
                prev_f1 = delta = None
                if previous and validation:
                    prior = {r['card_id']: r['intent_id'] for r in con.execute('SELECT card_id,intent_id FROM predictions WHERE model_version=?', (previous['version'],))}
                    if all(c['id'] in prior for c in validation):
                        prev_f1, _ = e.metric(truth, [prior[c['id']] for c in validation])
                        delta = macro_f1 - prev_f1
                with con:
                    con.execute('INSERT INTO model_runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
                                (version, round_data['fingerprint'], e.now(), round_data['trainCount'], len(e.SEEDS),
                                 len(validation), len(set(truth)), macro_f1, accuracy, decision_accuracy, prev_f1, delta))
                    con.executemany('INSERT INTO predictions VALUES (?,?,?,?,?,?)',
                                    [(c['id'], version, r['intentId'], r['decision'], r['confidence'], e.now()) for c, r in zip(cards, results)])
                    con.execute('CREATE TABLE IF NOT EXISTS training_jobs (job_id TEXT, version TEXT, worker_id TEXT, samples INTEGER, attempts INTEGER, duration_seconds REAL, completed_at TEXT)')
                    con.executemany('INSERT INTO training_jobs VALUES (?,?,?,?,?,?,?)',
                                    [(j['id'], version, j['worker'], len(j['samples']), j['attempts'], j['duration'], e.now()) for j in jobs])
            os.replace(temporary, e.MODEL_PATH)
            with e.MODEL_LOCK:
                e.MODEL = model
                e.LATEST = {'version': version}
                e.LAST_ERROR = None
            with self.lock:
                self.round = None
                self.jobs = {}
        except Exception as exc:
            with self.lock:
                self.round = None
                self.jobs = {}
                self.last_check = 0
            e.LAST_ERROR = str(exc)
            raise

    def status(self):
        with self.lock:
            return {'round': {k: v for k, v in self.round.items() if k not in ('cards', 'initial')} if self.round else None,
                    'jobs': [{'id': j['id'], 'status': j['status'], 'worker': j['worker'], 'samples': len(j['samples']),
                              'attempts': j['attempts'], 'durationSeconds': j.get('duration')} for j in self.jobs.values()],
                    'workers': [{'id': wid, 'online': time.time() - w['seen'] < 120} for wid, w in self.workers.items()]}
