"""Independent classifier over the labeling site's shared SQLite database."""
import hashlib
import hmac
import base64
import json
import os
import subprocess
import re
import sqlite3
import sys
import threading
import time
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import joblib
from urllib.parse import urlparse

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

HERE = Path(__file__).resolve().parent
DB_PATH = Path(os.getenv("DB_PATH", "/data/enigma.sqlite3"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", str(DB_PATH.parent / "enigma-model.joblib")))
SEEDS = json.loads((HERE / "seeds.json").read_text(encoding="utf-8"))
INTERVAL = max(30, int(os.getenv("ENGINE_INTERVAL_SECONDS", "120")))
INTENTS = ["Неясно / вне списка", "Интернет не работает", "Узнать тариф", "Нет связи", "Оспорить списание", "Платёж не зачислился", "Блокировка номера", "Медленный интернет", "Сменить тариф", "Отключить услугу", "Роуминг", "Настройки / модем", "Дата списания", "Пакет и остатки", "Подключить пакет", "Проверить баланс"]
MODEL_LOCK = threading.RLock()
MODEL = None
LATEST = None
LAST_ERROR = None
COORDINATOR = None

def now(): return datetime.now(timezone.utc).isoformat()
def connect():
    con = sqlite3.connect(DB_PATH, timeout=20)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA busy_timeout=20000")
    return con

def init_tables(con):
    con.execute("""CREATE TABLE IF NOT EXISTS model_runs(
      version TEXT PRIMARY KEY, fingerprint TEXT NOT NULL, created_at TEXT NOT NULL,
      training_count INTEGER NOT NULL, seed_count INTEGER NOT NULL, holdout_count INTEGER NOT NULL,
      supported_classes INTEGER NOT NULL, macro_f1 REAL, accuracy REAL,
      decision_accuracy REAL, previous_macro_f1_same_set REAL, delta_macro_f1 REAL)""")

def holdout(card):
    return card["source"] == "contest" and int(hashlib.sha256(card["id"].encode()).hexdigest(), 16) % 5 == 0

def read_cards(con):
    cards = [dict(row) for row in con.execute("SELECT id,body,source,target_votes FROM cards ORDER BY id")]
    votes = {}
    for row in con.execute("SELECT card_id,intent_id,decision FROM votes"):
        votes.setdefault(row["card_id"], []).append((row["intent_id"], row["decision"]))
    resolutions = {row["card_id"]:(row["intent_id"],row["decision"]) for row in con.execute("SELECT card_id,intent_id,decision FROM resolutions")}
    for card in cards:
        card_votes = votes.get(card["id"], [])
        label = resolutions.get(card["id"])
        if label is None and len(card_votes) >= card["target_votes"]:
            counts = {}
            for vote in card_votes: counts[vote] = counts.get(vote, 0) + 1
            winner = max(counts, key=counts.get)
            if counts[winner] / len(card_votes) >= .8: label = winner
        card["label"] = label
        card["holdout"] = holdout(card)
    from build_corpus import group_splits
    # Apply the same grouping as the exported corpus, including unlabelled cards.
    split_rows = group_splits([{"id": card["id"], "text": card["body"],
                               "split": "holdout" if card["holdout"] else "train"} for card in cards])
    for card, split_row in zip(cards, split_rows):
        card["holdout"] = split_row["split"] == "holdout"
    return cards

def fingerprint(cards):
    values = [(c["id"], c["body"], c["source"], c["label"], c["holdout"]) for c in cards]
    mode = os.getenv('ENGINE_MODE', 'distributed')
    if mode == 'dot':
        values.append(('model', 'v8-request-hybrid',
                       hashlib.sha256(b''.join((HERE / name).read_bytes() for name in
                                       ('seeds.json', 'seeds_extra.json', 'seeds_contrast.json',
                                        'dot_model.py', 'train_generations.py', 'train_experiment_v2.py'))).hexdigest()))
    return hashlib.sha256(json.dumps(values,ensure_ascii=False,sort_keys=True).encode()).hexdigest()

def make_model(target):
    features = FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1,2), sublinear_tf=True, max_features=12000)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2,4), sublinear_tf=True, max_features=12000)),
    ])
    return make_pipeline(features, LogisticRegression(max_iter=400, class_weight="balanced"))

def policy_decision(intent, message, learned):
    text = message.lower()
    if intent == 0:
        if re.fullmatch(r"[\s!?.,]*(здравствуйте|привет|добрый (день|вечер)|да|нет|специалист|оператор|помогите|[а-яё]+)[\s!?.,]*", text): return "clarify"
        return "handoff"
    if intent == 4 and re.search(r"вернит|вернуть|возврат|компенсац|отмените списан", text): return "handoff"
    if intent == 6 and re.search(r"\b(заблокируйте|заблокировать|разблокируйте|разблокировать|блокируйте)\b", text): return "handoff"
    if intent == 5 and re.search(r"коррекц|исправьте баланс|вручную зачисл", text): return "handoff"
    return learned

class Classifier:
    def __init__(self, samples):
        texts = [x["text"] for x in samples]
        self.intent_model = make_model("intent")
        self.intent_model.fit(texts, [x["intent_id"] for x in samples])
        self.decision_model = make_model("decision")
        self.decision_model.fit(texts, [x["decision"] for x in samples])
    def predict(self, texts):
        if not texts: return []
        probabilities = self.intent_model.predict_proba(texts)
        classes = self.intent_model.classes_
        decisions = self.decision_model.predict(texts)
        result = []
        for text, probs, learned in zip(texts, probabilities, decisions):
            order = probs.argsort()[::-1]
            intent = int(classes[order[0]])
            result.append({"intentId":intent,"decision":policy_decision(intent,text,str(learned)),"confidence":int(round(float(probs[order[0]])*100)),"top3":[{"intentId":int(classes[i]),"name":INTENTS[int(classes[i])],"score":round(float(probs[i]),3)} for i in order[:3]]})
        return result

def metric(truth, predicted):
    if not truth: return None, None
    return float(f1_score(truth,predicted,labels=list(range(16)),average="macro",zero_division=0)),float(accuracy_score(truth,predicted))

def train_once():
    global MODEL, LATEST, LAST_ERROR
    if not DB_PATH.exists(): raise RuntimeError("Общая база ещё не создана сайтом разметки")
    with connect() as con:
        init_tables(con)
        cards = read_cards(con)
        if not cards: raise RuntimeError("В базе пока нет карточек")
        mark = fingerprint(cards)
        previous = con.execute("SELECT * FROM model_runs ORDER BY created_at DESC LIMIT 1").fetchone()
        if previous and previous["fingerprint"] == mark and MODEL_PATH.exists() and (
                os.getenv('ENGINE_MODE') != 'dot' or previous['version'].startswith('dot-v8-')):
            with MODEL_LOCK:
                LATEST = dict(previous)
                LAST_ERROR = None
            return False
        confirmed = [c for c in cards if c["label"] is not None]
        train = [c for c in confirmed if not c["holdout"]]
        validation = [c for c in confirmed if c["holdout"]]
        real = [{"text":c["body"],"intent_id":c["label"][0],"decision":c["label"][1]} for c in train]
        seeds = SEEDS
        if os.getenv('ENGINE_MODE') == 'dot':
            from train_experiment import read_seeds
            from train_experiment_v2 import normalize
            from dot_model import DotClassifier
            occupied = {normalize(c['body']) for c in cards}
            extra = [s for s in read_seeds(HERE / 'seeds_extra.json') if normalize(s['text']) not in occupied]
            occupied.update(normalize(s['text']) for s in SEEDS + extra)
            contrast = []
            for sample in read_seeds(HERE / 'seeds_contrast.json'):
                key = normalize(sample['text'])
                if key not in occupied:
                    contrast.append(sample)
                    occupied.add(key)
            seeds = SEEDS + extra + contrast
            model = DotClassifier(real, seeds, len(SEEDS) + len(extra), policy_decision, INTENTS)
        else:
            model = Classifier(seeds + real)
        results = model.predict([c["body"] for c in cards])
        version = ("dot-v8-" if os.getenv('ENGINE_MODE') == 'dot' else "v") + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + mark[:8]
        by_id = {c["id"]:r for c,r in zip(cards,results)}
        truth = [c["label"][0] for c in validation]
        predicted = [by_id[c["id"]]["intentId"] for c in validation]
        macro_f1, accuracy = metric(truth,predicted)
        decision_accuracy = float(accuracy_score([c["label"][1] for c in validation],[by_id[c["id"]]["decision"] for c in validation])) if validation else None
        prev_f1 = delta = None
        if previous and validation:
            prior = {r["card_id"]:r["intent_id"] for r in con.execute("SELECT card_id,intent_id FROM predictions WHERE model_version=?",(previous["version"],))}
            overlap = [c for c in validation if c["id"] in prior]
            if len(overlap) == len(validation):
                prev_f1,_ = metric(truth,[prior[c["id"]] for c in validation])
                delta = macro_f1 - prev_f1
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary = MODEL_PATH.with_name(MODEL_PATH.name + ".tmp")
        joblib.dump({"model":model,"version":version}, temporary)
        with con:
            con.execute("INSERT INTO model_runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",(version,mark,now(),len(train),len(seeds),len(validation),len(set(truth)),macro_f1,accuracy,decision_accuracy,prev_f1,delta))
            con.executemany("INSERT INTO predictions (card_id,model_version,intent_id,decision,confidence,created_at) VALUES (?,?,?,?,?,?)",[(c["id"],version,r["intentId"],r["decision"],r["confidence"],now()) for c,r in zip(cards,results)])
        os.replace(temporary, MODEL_PATH)
        with MODEL_LOCK:
            MODEL = model
            LATEST = dict(con.execute("SELECT * FROM model_runs WHERE version=?",(version,)).fetchone())
            LAST_ERROR = None
        print(f"trained {version}: {len(train)} confirmed train, {len(validation)} holdout, F1={macro_f1}",flush=True)
        return True

def train_corpus_once():
    """Train Dot v8 from the exported, fixed-split corpus without the labeling-site DB."""
    global MODEL, LATEST, LAST_ERROR
    corpus_path = Path(os.getenv("CORPUS_PATH", str(HERE / "corpus.jsonl")))
    if not corpus_path.is_file():
        raise RuntimeError(f"Нет корпуса {corpus_path}; соберите его через build_corpus.py")
    rows = [json.loads(line) for line in corpus_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    train = [row for row in rows if row["split"] == "train"]
    validation = [row for row in rows if row["split"] == "holdout"]
    if not train or not validation or {row["group_id"] for row in train} & {row["group_id"] for row in validation}:
        raise ValueError("Корпус пуст или пересекаются группы train и holdout")
    mark = hashlib.sha256(corpus_path.read_bytes() + b"dot-v8" + b"".join(
        (HERE / name).read_bytes() for name in ("seeds.json", "seeds_extra.json", "seeds_contrast.json", "dot_model.py")
    )).hexdigest()
    version = "dot-v8-corpus-" + mark[:12]
    if MODEL_PATH.exists():
        saved = joblib.load(MODEL_PATH)
        if saved.get("version") == version:
            with MODEL_LOCK:
                MODEL = saved["model"]
                LATEST = saved.get("latest")
                LAST_ERROR = None
            return False
    from train_experiment import read_seeds
    from train_experiment_v2 import normalize
    from dot_model import DotClassifier
    occupied = {normalize(row["text"]) for row in rows}
    extra = [row for row in read_seeds(HERE / "seeds_extra.json") if normalize(row["text"]) not in occupied]
    occupied.update(normalize(row["text"]) for row in SEEDS + extra)
    contrast = []
    for row in read_seeds(HERE / "seeds_contrast.json"):
        key = normalize(row["text"])
        if key not in occupied:
            contrast.append(row)
            occupied.add(key)
    real = [{"text": row["text"], "intent_id": row["intent_id"], "decision": row["decision"]} for row in train]
    model = DotClassifier(real, SEEDS + extra + contrast, len(SEEDS) + len(extra), policy_decision, INTENTS)
    predicted = model.predict([row["text"] for row in validation])
    truth = [row["intent_id"] for row in validation]
    macro_f1, accuracy = metric(truth, [row["intentId"] for row in predicted])
    latest = {"version": version, "training_count": len(train), "seed_count": len(SEEDS) + len(extra) + len(contrast),
              "holdout_count": len(validation), "supported_classes": len(set(truth)), "macro_f1": macro_f1,
              "accuracy": accuracy, "decision_accuracy": float(accuracy_score(
                  [row["decision"] for row in validation], [row["decision"] for row in predicted])),
              "delta_macro_f1": None, "created_at": now()}
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = MODEL_PATH.with_name(MODEL_PATH.name + ".tmp")
    joblib.dump({"model": model, "version": version, "latest": latest}, temporary)
    os.replace(temporary, MODEL_PATH)
    with MODEL_LOCK:
        MODEL, LATEST, LAST_ERROR = model, latest, None
    print(f"trained {version}: {len(train)} train, {len(validation)} holdout, F1={macro_f1}", flush=True)
    return True

def status():
    if os.getenv("ENGINE_MODE") == "corpus":
        return {"latest": LATEST, "history": [LATEST] if LATEST else [], "uncertain": [],
                "error": LAST_ERROR, "classes": INTENTS, "training": None}
    if not DB_PATH.exists(): return {"error":"База сайта ещё не создана","latest":None,"history":[],"training":COORDINATOR.status() if COORDINATOR else None}
    with connect() as con:
        init_tables(con)
        runs = [dict(r) for r in con.execute("SELECT * FROM model_runs ORDER BY created_at DESC LIMIT 12")]
        current = runs[0] if runs else None
        uncertain=[]
        if current:
            pending={c["id"] for c in read_cards(con) if c["label"] is None}
            uncertain=[dict(r) for r in con.execute("SELECT c.id,c.body,c.source,p.intent_id,p.decision,p.confidence FROM predictions p JOIN cards c ON c.id=p.card_id WHERE p.model_version=? ORDER BY p.confidence ASC",(current["version"],)) if r["id"] in pending][:15]
        return {"latest":current,"history":runs,"uncertain":uncertain,"error":LAST_ERROR,"classes":INTENTS,
                "training":COORDINATOR.status() if COORDINATOR else None}

class Handler(BaseHTTPRequestHandler):
    def log_message(self,fmt,*args): print(fmt%args,flush=True)
    def send(self,code,payload,content_type="application/json"):
        body = (json.dumps(payload,ensure_ascii=False).encode() if content_type=="application/json" else payload.encode())
        self.send_response(code);self.send_header("Content-Type",content_type);self.send_header("Content-Length",str(len(body)));self.send_header("Cache-Control","no-store");self.end_headers();self.wfile.write(body)
    def authorized(self):
        username=os.getenv("ENGINE_ADMIN_USER", "")
        password=os.getenv("ENGINE_ADMIN_PASSWORD", "")
        header=self.headers.get("Authorization", "")
        expected="Basic "+base64.b64encode(f"{username}:{password}".encode()).decode()
        return bool(username and password and hmac.compare_digest(header,expected))
    def require_admin(self):
        if self.authorized():return True
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="ENIGMA engine"')
        self.send_header("Content-Length","0")
        self.send_header("Cache-Control","no-store")
        self.end_headers()
        return False
    def do_GET(self):
        path=urlparse(self.path).path
        if path=="/health":return self.send(200,{"ok":MODEL is not None if os.getenv("ENGINE_MODE") == "corpus" else DB_PATH.exists(),"modelReady":MODEL is not None})
        if not self.require_admin():return
        if path=="/api/status":return self.send(200,status())
        if path!="/":return self.send(404,{"error":"not found"})
        return self.send(200,DASHBOARD,"text/html; charset=utf-8")
    def do_POST(self):
        path=urlparse(self.path).path
        if path not in ("/api/classify", "/api/worker/claim", "/api/worker/complete"):return self.send(404,{"error":"not found"})
        if path.startswith("/api/worker/"):
            token=os.getenv("ENGINE_WORKER_TOKEN", "")
            if not COORDINATOR or not token or not hmac.compare_digest(self.headers.get("Authorization", ""), "Bearer " + token):
                return self.send(403,{"error":"forbidden"})
        elif not self.require_admin():return
        limit=2_000_000 if path=="/api/worker/complete" else 10000
        length=int(self.headers.get("Content-Length","0"))
        if length>limit:return self.send(413,{"error":"too large"})
        try:
            data=json.loads(self.rfile.read(length))
            if path.startswith("/api/worker/"):
                worker_id=data.get("workerId")
                if not isinstance(worker_id,str) or not 1<=len(worker_id)<=80:raise ValueError("invalid workerId")
                if path.endswith("/claim"):return self.send(200,{"job":COORDINATOR.claim(worker_id)})
                COORDINATOR.complete(worker_id,data)
                return self.send(200,{"ok":True})
            message=str(data.get("text","")).strip()
            if not 1<=len(message)<=3000:raise ValueError("text length must be 1–3000")
            with MODEL_LOCK: model = MODEL
            if model is None:return self.send(503,{"error":"model not ready"})
            result=model.predict([message])[0]
            return self.send(200,result)
        except (ValueError,TypeError,json.JSONDecodeError) as e:return self.send(400,{"error":str(e)})

DASHBOARD = """<!doctype html><html lang=ru><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>ENIGMA · ИИ-движок</title><style>
*{box-sizing:border-box}body{font:16px/1.5 system-ui,Arial,sans-serif;margin:0;background:#f5f6fa;color:#1a2241}header{background:#111735;color:white;padding:20px 5vw}header b{font-size:23px;letter-spacing:.08em}header span{color:#aba6ff;margin-left:12px}main{max-width:1100px;margin:35px auto;padding:0 20px}h1{font-size:32px;margin:0 0 8px}p{color:#66718e}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:25px 0}.box,.panel{background:white;border:1px solid #e5e8f1;border-radius:13px;padding:20px}.box small{display:block;color:#7c86a1;font-weight:700}.box strong{font-size:26px;display:block;margin-top:5px}.panel{margin-bottom:15px}table{width:100%;border-collapse:collapse}th,td{text-align:left;padding:10px;border-bottom:1px solid #edf0f5;font-size:13px}th{color:#828ba0}code{background:#eeeefe;padding:3px 5px;border-radius:4px}.muted{color:#8b94a7;font-size:13px}.up{color:#218865}.down{color:#c04d56}@media(max-width:700px){.grid{grid-template-columns:repeat(2,1fr)}table{display:block;overflow:auto}}
</style><header><b>ENIGMA</b><span>ИИ-ДВИЖОК</span></header><main><h1>Качество классификатора</h1><p>Модель обновляется после появления подтверждённых меток. Проверочная выборка не участвует в обучении.</p><div id=content>Загрузка…</div></main><script>
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const pct=x=>x==null?'—':(x*100).toFixed(1)+'%';
async function load(){try{const d=await (await fetch('/api/status')).json();const r=d.latest;if(!r){document.querySelector('#content').innerHTML='<div class=panel>Модель ожидает базу карточек или первый запуск обучения. '+esc(d.error||'')+'</div>';return}document.querySelector('#content').innerHTML=`<div class=grid><div class=box><small>Macro-F1 · 16 классов</small><strong>${pct(r.macro_f1)}</strong></div><div class=box><small>Дельта к прошлой версии</small><strong class='${r.delta_macro_f1>=0?'up':'down'}'>${r.delta_macro_f1==null?'—':(r.delta_macro_f1>=0?'+':'')+(r.delta_macro_f1*100).toFixed(1)+' п.п.'}</strong></div><div class=box><small>Размечено для обучения</small><strong>${r.training_count}</strong></div><div class=box><small>Проверочные карточки</small><strong>${r.holdout_count}</strong></div></div><div class=panel><b>Текущая версия:</b> <code>${esc(r.version)}</code><p class=muted>Точность намерения: ${pct(r.accuracy)} · точность решения: ${pct(r.decision_accuracy)} · классов в проверке: ${r.supported_classes}/16. Дельта сравнивает две версии на одних и тех же карточках.</p></div><div class=panel><h2>Наименее уверенные карточки</h2><table><tr><th>ID</th><th>Текст</th><th>Прогноз</th><th>Уверенность</th></tr>${d.uncertain.map(x=>`<tr><td>${esc(x.id)}</td><td>${esc(x.body)}</td><td>${esc(x.intent_id)} · ${esc(x.decision)}</td><td>${esc(x.confidence)}%</td></tr>`).join('')}</table></div><div class=panel><h2>Распределённое обучение</h2><p>Воркеры онлайн: ${d.training?.workers.filter(w=>w.online).length??0} · этап: ${esc(d.training?.round?.status||'ожидание')}</p><table><tr><th>Задание</th><th>Воркер</th><th>Статус</th><th>Примеры</th><th>Время</th></tr>${(d.training?.jobs||[]).map(j=>`<tr><td>${esc(j.id)}</td><td>${esc(j.worker||'—')}</td><td>${esc(j.status)}</td><td>${esc(j.samples)}</td><td>${esc(j.durationSeconds??'—')} с</td></tr>`).join('')}</table></div><div class=panel><h2>История версий</h2><table><tr><th>Версия</th><th>Обучающих</th><th>Проверочных</th><th>Macro-F1</th><th>Дельта</th></tr>${d.history.map(x=>`<tr><td>${esc(x.version)}</td><td>${x.training_count}</td><td>${x.holdout_count}</td><td>${pct(x.macro_f1)}</td><td>${x.delta_macro_f1==null?'—':(x.delta_macro_f1*100).toFixed(1)+' п.п.'}</td></tr>`).join('')}</table></div>`}catch(e){document.querySelector('#content').textContent='Ошибка связи: '+e}}load();setInterval(load,30000)
</script></html>"""

def worker():
    global LAST_ERROR, MODEL, LATEST
    while True:
        try:
            completed = subprocess.run([sys.executable, str(HERE / "engine.py"), "once"],
                                       capture_output=True, text=True, timeout=max(60, int(os.getenv("ENGINE_TRAIN_TIMEOUT_SECONDS", "600"))))
            if completed.returncode:
                raise RuntimeError((completed.stderr or completed.stdout).strip()[-1000:])
            saved = joblib.load(MODEL_PATH)
            with MODEL_LOCK:
                MODEL = saved["model"]
                LAST_ERROR = None
            with connect() as con:
                LATEST = dict(con.execute("SELECT * FROM model_runs WHERE version=?", (saved["version"],)).fetchone())
        except Exception as e:
            LAST_ERROR=str(e)
            print(f"engine error: {e}",flush=True)
        time.sleep(INTERVAL)

def restore_model():
    global MODEL, LATEST
    if not MODEL_PATH.exists(): return
    saved = joblib.load(MODEL_PATH)
    if os.getenv('ENGINE_MODE') == 'corpus':
        with MODEL_LOCK:
            MODEL = saved["model"]
            LATEST = saved.get("latest")
        return
    if os.getenv('ENGINE_MODE') == 'dot' and not saved['version'].startswith('dot-v8-'):
        return
    with MODEL_LOCK: MODEL = saved["model"]
    if DB_PATH.exists():
        with connect() as con:
            init_tables(con)
            row = con.execute("SELECT * FROM model_runs WHERE version=?", (saved["version"],)).fetchone()
            LATEST = dict(row) if row else None

if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="once":
        (train_corpus_once if os.getenv("ENGINE_MODE") == "corpus" else train_once)()
        print(json.dumps(status(),ensure_ascii=False,indent=2))
    elif len(sys.argv)>1 and sys.argv[1]=="serve":
        if not os.getenv("ENGINE_ADMIN_USER") or not os.getenv("ENGINE_ADMIN_PASSWORD"):
            raise RuntimeError("ENGINE_ADMIN_USER and ENGINE_ADMIN_PASSWORD required")
        if os.getenv("ENGINE_MODE", "distributed")=="distributed":
            import distributed
            if not os.getenv("ENGINE_WORKER_TOKEN"):
                raise RuntimeError("ENGINE_WORKER_TOKEN required in distributed mode")
            COORDINATOR=distributed.Coordinator(sys.modules[__name__])
        try: restore_model()
        except Exception as e: print(f"model restore error: {e}", flush=True)
        if os.getenv("ENGINE_MODE") == "corpus":
            try: train_corpus_once()
            except Exception as e:
                LAST_ERROR = str(e)
                print(f"corpus training error: {e}", flush=True)
        elif COORDINATOR:
            def scheduler():
                while True:
                    try: COORDINATOR.prepare()
                    except Exception as e: print(f"coordinator error: {e}",flush=True)
                    time.sleep(5)
            threading.Thread(target=scheduler,daemon=True).start()
        else: threading.Thread(target=worker,daemon=True).start()
        host=os.getenv("ENGINE_HOST","0.0.0.0");port=int(os.getenv("ENGINE_PORT","8081"))
        print(f"Engine dashboard on {host}:{port}",flush=True)
        ThreadingHTTPServer((host,port),Handler).serve_forever()
    else:
        print("usage: python engine.py [once|serve]",file=sys.stderr);sys.exit(2)
