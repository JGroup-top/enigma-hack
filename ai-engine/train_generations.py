"""Explore classifier generations without scoring the official holdout."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
import numpy as np
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import normalize as row_normalize
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

import engine
from train_experiment import read_seeds
from train_experiment_v2 import normalize, split, metrics, pipeline

NAMES = ('v2-fixed', 'v3-contrast', 'v3-real-weight', 'v4-topics', 'v4-svm', 'v4-ensemble',
         'v5-prototype', 'v5-real-neighbors', 'v5-class-balanced', 'v6-contrast-low', 'v6-contrast-mid', 'v6-contrast-high', 'v6-v2-contrast', 'v7-pair-conservative', 'v7-pair-broad', 'v7-pair-contrast', 'v8-request', 'v8-request-contrast', 'v8-request-hybrid', 'v8-contrast-max')

def contrast_votes(text):
    text = normalize(text)
    votes = np.zeros(16)
    def has(pattern):
        return bool(re.search(pattern, text))
    def add(intent, value, *conditions):
        if all(has(p) for p in conditions):
            votes[intent] += value
    add(0, 1, r'^(?:(?:здравствуйте|привет|добрый день) )?(?:(?:живой )?оператор\w*|специалист\w*|да|нет|спасибо|здравствуйте|привет|добрый день)(?: пожалуйста)?$')
    add(0, 1, r'(?:не на тот номер|на чужой номер|ошибоч\w* номер|чуж\w* сим|перевод\w* между номер|e[ -]?sim|виртуальн\w* сим|перенос\w* номер|к[эе]шбэк|детализац)')
    add(1, .6, r'(?:интернет|мобильн\w+ данн)', r'(?:совсем не|вообще не|ни один сайт|ни одно приложение|пишет нет подключения|нет доступа)')
    add(2, .9, r'(?:какой|какая|какие|назван|сколько стоит|что вход)', r'(?:свой|мой|у меня|мо[её]м|текущ|действующ|сейчас|подключен)', r'тариф')
    add(3, .85, r'(?:нет сети|нет сигнала|нет связи|нет обслуживания|только sos|только экстренн|не могу дозвон|никто не может дозвон|не видит сим|не ловит сеть)')
    add(4, .9, r'(?:за что|за какую|вернуть|верните|два раза|дважды|не соглас)', r'(?:списа|снял|снима|плату|вернуть деньг|верните деньг)')
    add(5, .9, r'(?:пополни|пополне|оплатил|оплатила|чек|квитанц|перевел)', r'(?:не приш|не дош|не зачис|не поступ|не измен|не пополн|не появился|так и не)')
    add(6, 1, r'(?:блокир|блокиров|блоке|заблоки|разблок)', r'(?:номер|сим|украл|потерял)')
    add(7, .9, r'(?:интернет|скорост|сайт|страниц|соединен)', r'(?:медлен|тормоз|лага|еле|низк\w* скорост|плох\w* скорост|долго загру|долго груз)')
    add(8, 1, r'(?:сменить|смена|перейти|переведите|поменять|подберите|подобрать|другой|другому|новый|подешевле|тариф дешевле)', r'тариф')
    add(9, .8, r'(?:отключ|выключ|убрать|уберите|отпис|отмен|прекрат)', r'(?:подпис|опци|услу|переадрес|пакет)')
    add(10, .95, r'(?:роуминг|за границ|за рубеж|в друг\w* стран|в друг\w* област|в друг\w* регион|домашн\w* регион|в поездке|в отпуске за|за предел)')
    add(11, 1, r'(?:\bapn\b|режим\w* модем|роутер|модем|разда[чть]|раздавать|раздает|точк\w* доступ)')
    add(12, .95, r'(?:когда|дат[ауые]|какого числа|на какой день|следующ)', r'(?:спиша|спиш|сним|списа|абонплат|абонентск\w* плат|оплат\w* тариф)')
    add(13, .85, r'(?:сколько.*ост|остат|законч|исчерпа|доступно|кончились|лимит)', r'(?:пакет|гиг|мину[тт]|трафик|мегаб|смс|\bгб\b)')
    add(14, .95, r'(?:докуп|подключ|активир|добав|включ|купить)', r'(?:опци|пакет|услуг|гиг|смс|мегаб|обещан\w* платеж|\bгб\b)')
    add(15, .95, r'(?:сколько|какой|проверь|проверить|узнать|посмотреть|подскаж|покаж)', r'(?:баланс|денег|остат\w* денег|рубл|денеж\w* счет)')
    # Prefer the explicit request when its wording provides direct contrast.
    if votes[10] > 0 and votes[8] == 0:
        votes[[1,3,7]] *= .4
    if votes[11] > 0:
        votes[[1,7]] *= .4
    if votes[14] > 0 and not has(r'не (?:хочу )?(?:подключ|докуп|покуп)'):
        votes[13] *= .45
    if votes[4] > 0 and has(r'верни|верну|возврат|верните'):
        votes[9] *= .35
    if votes[0] > 0 and has(r'на чужой номер|не на тот номер|ошибоч\w* номер'):
        votes[5] *= .25
    return votes

def with_contrast(probs, texts, strength):
    votes = np.stack([contrast_votes(t) for t in texts])
    return (np.log(np.clip(probs, 1e-8, 1)) + strength * votes).argmax(axis=1).tolist()

KNOWN_PAIRS = {(0,2),(0,3),(0,5),(0,10),(0,14),(1,3),(1,7),(1,10),(1,11),
               (2,8),(4,5),(4,9),(4,12),(4,13),(5,15),(7,8),(8,14),(12,13),(13,14),(13,15)}

def rerank(prob, a, b, y, w):
    top = np.argsort(prob, axis=1)[:, -2:]
    trained = {}
    plain = prob.argmax(axis=1).tolist()
    moderate, broad = plain.copy(), plain.copy()
    for i, pair_idx in enumerate(top):
        j, k = map(int, pair_idx)
        pair = tuple(sorted((j, k)))
        if pair not in KNOWN_PAIRS or prob[i,k] > 4 * prob[i,j]:
            continue
        if pair not in trained:
            mask = np.isin(y, pair)
            trained[pair] = LogisticRegression(C=4, max_iter=500).fit(a[mask], y[mask], sample_weight=w[mask])
        local = trained[pair]
        proposal = local.predict_proba(b[i:i+1])[0]
        if proposal.max() >= .68:
            broad[i] = int(local.classes_[proposal.argmax()])
        if proposal.max() >= .76 and prob[i,k] <= 2 * prob[i,j]:
            moderate[i] = int(local.classes_[proposal.argmax()])
    return moderate, broad

def request_words(text):
    text = normalize(text)
    text = re.sub(r'\b(?:здравствуйте|здравствуй|здраствуйте|доброго времени суток|добрый день|доброе утро|добрый вечер|привет|будьте добры|пожалуйста|заранее спасибо|подскажите|помогите)\b', ' ', text)
    text = re.sub(r'\b\d+(?:[,.]\d+)?\b', ' число ', text)
    for pattern, replacement in [(r'\b(?:сим карта|симки|sim карта|симка)\b',' симкарта '),
                                 (r'\b(?:вифи|вай фай|wifi|wi fi|вафай)\b',' вайфай '),
                                 (r'\b(?:гбайт\w*|гигабайт\w*|гигов|гигами|гб)\b',' гиг '),
                                 (r'\b(?:рублей|рубля|рубли|р)\b',' рубль '),
                                 (r'\b(?:абонентская плата|абонентскую плату|абонплаты|абонплату)\b',' абонплата ')]:
        text = re.sub(pattern, replacement, text)
    return ' '.join(text.split())

def probabilities(model, data):
    return model.predict_proba(data)

def predict(old, new, fit, val):
    old_rows = old + fit
    samples = old + new + fit
    y0 = np.asarray([r['intent_id'] for r in old_rows])
    y = np.asarray([r['intent_id'] for r in samples])
    x = [r['text'] for r in samples]
    z = [r['text'] for r in val]
    w = np.r_[np.full(len(old), .85), np.full(len(new), .85), np.full(len(fit), 2.)]
    p0 = pipeline('domain-low').fit([r['text'] for r in old_rows], y0).predict_proba(z)
    p3 = pipeline('domain-low').fit(x, y).predict_proba(z)
    p_weight = pipeline('domain-low').fit(x, y, intent__sample_weight=w).predict_proba(z)
    extract = clone(pipeline('domain-mid').named_steps['text'])
    extract.transformer_list.append(('words-normalized', TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2))))
    extract.transformer_weights['words-normalized'] = .7
    a, b = extract.fit_transform(x), extract.transform(z)
    p_topic = probabilities(LogisticRegression(C=8, max_iter=1000).fit(a, y, sample_weight=w), b)
    p_bal = probabilities(LogisticRegression(C=6, max_iter=1000, class_weight='balanced').fit(a, y, sample_weight=w), b)
    svm = LinearSVC(C=1.5, random_state=42).fit(a, y, sample_weight=w)
    raw = svm.decision_function(b)
    svm_prob = np.exp(4 * (raw - raw.max(axis=1, keepdims=True)))
    svm_prob /= svm_prob.sum(axis=1, keepdims=True)
    ens = .25 * p0 + .20 * p_weight + .35 * p_topic + .20 * svm_prob

    unit_a, unit_b = row_normalize(a), row_normalize(b)
    sim = cosine_similarity(unit_b, unit_a)
    best = [np.sort(sim[:, y == k], axis=1)[:, -3:] for k in range(16)]
    proto = np.stack([.65 * m[:, -1] + .35 * m.mean(axis=1) for m in best], 1)
    prototype = np.exp(9 * (proto - proto.max(axis=1, keepdims=True)))
    prototype /= prototype.sum(axis=1, keepdims=True)
    real = sim[:, -len(fit):]
    real_y = y[-len(fit):]
    nearest = np.argsort(real, axis=1)[:, -5:]
    neighbors = np.asarray([np.bincount(real_y[ix], weights=np.exp(10 * row[ix]), minlength=16)
                            for ix, row in zip(nearest, real)])
    neighbors /= neighbors.sum(axis=1, keepdims=True)
    results = dict(zip(NAMES, [p.argmax(axis=1).tolist() for p in (p0, p3, p_weight, p_topic, svm_prob, ens,
                  .72 * ens + .28 * prototype, .78 * ens + .22 * neighbors, .5 * ens + .5 * p_bal)]))
    results.update({name: with_contrast(source,z,strength) for name,source,strength in [('v6-contrast-low',ens,.65),('v6-contrast-mid',ens,1.3),('v6-contrast-high',ens,2.1),('v6-v2-contrast',p0,1.3)]})
    conservative, broad = rerank(ens, a, b, y, w)
    rules = np.stack([contrast_votes(t) for t in z])
    weighted = ens * np.exp(.85 * rules)
    weighted /= weighted.sum(axis=1, keepdims=True)
    _, combined = rerank(weighted, a, b, y, w)
    results.update({'v7-pair-conservative': conservative, 'v7-pair-broad': broad, 'v7-pair-contrast': combined})
    cleaner = pipeline('domain-mid')
    cleaner.named_steps['text'].transformer_list.append(('request', TfidfVectorizer(preprocessor=request_words, ngram_range=(1, 2))))
    cleaner.named_steps['text'].transformer_weights['request'] = 1.15
    p_request = cleaner.fit(x, y, intent__sample_weight=w).predict_proba(z)
    p_hybrid = .45 * p_request + .55 * ens
    results.update({'v8-request': p_request.argmax(axis=1).tolist(),
                    'v8-request-contrast': with_contrast(p_request,z,1.8),
                    'v8-request-hybrid': with_contrast(p_hybrid,z,2.1),
                    'v8-contrast-max': with_contrast(ens,z,3.0)})
    return results

def scores(rows, old, new, repetitions=(42,17,91)):
    repeats = []
    error_counts = {k: Counter() for k in NAMES}
    for seed in repetitions:
        y = []
        preds = {k: [] for k in NAMES}
        for t, v in split(rows, 4, seed):
            fit, val = [rows[i] for i in t], [rows[i] for i in v]
            y.extend(x['intent_id'] for x in val)
            for name, result in predict(old, new, fit, val).items():
                preds[name].extend(result)
        repeats.append({'seed':seed, **{k:metrics(y,p) for k,p in preds.items()}})
        for k,p in preds.items():
            error_counts[k].update((a,b) for a,b in zip(y,p) if a != b)
    averages = {k:{m:float(np.mean([r[k][m] for r in repeats])) for m in ('accuracy','macro_f1')} for k in NAMES}
    winner = max(NAMES, key=lambda k:(averages[k]['accuracy'],averages[k]['macro_f1']))
    return {'repeats':repeats, 'mean':averages, 'development_winner':winner,
            'top_errors':{k:[{'truth':a,'prediction':b,'count':n} for (a,b),n in error_counts[k].most_common(10)]
                          for k in ('v2-fixed',winner)}}

def load_data(corpus, seeds, contrast):
    all_rows = [json.loads(x) for x in corpus.read_text(encoding='utf-8').splitlines() if x.strip()]
    train = [r for r in all_rows if r['split'] == 'train']
    holdout = [r for r in all_rows if r['split'] == 'holdout']
    if not train or not holdout or len(train) + len(holdout) != len(all_rows) or len({r['id'] for r in all_rows}) != len(all_rows) or {r['group_id'] for r in train} & {r['group_id'] for r in holdout}:
        raise ValueError('Invalid or overlapping dataset groups')
    real = {normalize(r['text']) for r in all_rows}
    old = engine.SEEDS + [x for x in read_seeds(seeds) if normalize(x['text']) not in real]
    excluded = real | {normalize(x['text']) for x in old}
    fresh = []
    for x in read_seeds(contrast):
        key = normalize(x['text'])
        if key not in excluded:
            fresh.append(x)
            excluded.add(key)
    return train, old, fresh

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--seeds', type=Path, default=Path(__file__).with_name('seeds_extra.json'))
    parser.add_argument('--contrast', type=Path, default=Path(__file__).with_name('seeds_contrast.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check-new-splits', choices=NAMES, help='evaluate a frozen candidate on differently seeded development folds')
    args = parser.parse_args()
    train, old, fresh = load_data(args.corpus, args.seeds, args.contrast)
    with threadpool_limits(limits=1):
        report = scores(train, old, fresh, (23,65,112) if args.check_new_splits else (42,17,91))
    if args.check_new_splits:
        candidate = args.check_new_splits
        keep = {'v2-fixed', candidate}
        report['frozen_candidate'] = candidate
        report.pop('development_winner')
        report.pop('top_errors')
        report['mean'] = {k:v for k,v in report['mean'].items() if k in keep}
        report['repeats'] = [{k:v for k,v in row.items() if k == 'seed' or k in keep} for row in report['repeats']]
    report.update(train_count=len(train), previous_seed_count=len(old), new_seed_count=len(fresh), holdout_scored=False)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k != 'repeats'}, ensure_ascii=False))

if __name__ == '__main__':
    main()

