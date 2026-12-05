"""Nested grouped comparison for the intent classifier. Does not score holdout."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer

import engine
from train_experiment import read_seeds

DOMAIN = {
    'addressed': r'\b(?:здравств|добр\w* (?:день|вечер)|привет|спасибо)',
    'human': r'\b(?:оператор\w*|специалист\w*|сотрудник\w*)',
    'outside': r'\b(?:esim|еsim|паспорт\w*|переоформ\w*|кешб\w*|кэшб\w*|детализац\w*|договор\w*|сбп)\b',
    'data': r'\b(?:интернет\w*|мобильн\w* данн\w*|трафик\w*|подключени\w*|4g|lte|вайфа\w*)\b',
    'down': r'\b(?:переста\w*|пропал\w*|не работает|не открыва\w*|не груз\w*|не подключа\w*|нет подключ\w*|отсутств\w*)\b',
    'slow': r'\b(?:скорост\w*|медлен\w*|тормоз\w*|лага\w*|еле|завис\w*|долго|полз\w*)\b',
    'radio': r'\b(?:звон\w*|вызов\w*|связ\w*|антенн\w*|сигнал\w*|недоступ\w*|дозвон\w*|sos|сим\w*|сет[ьи])\b',
    'plan': r'\b(?:тариф\w*|абонентск\w* плат\w*|абонплат\w*)\b',
    'current': r'\b(?:какой|какая|какие|названи\w*|называ\w*|услови\w*|входит|действующ\w*|текущ\w*|стоит)\b',
    'change': r'\b(?:поменя\w*|смен\w*|перейт\w*|перевед\w*|подбер\w*|подобр\w*|замен\w*|другой|другом|новый|подешевл\w*|выгод\w*|безлимит\w*)\b',
    'charge': r'\b(?:списа\w*|спиш\w*|снима\w*|сним\w*|снял\w*|удерж\w*)\b',
    'dispute': r'\b(?:за что|верните|вернуть|возврат\w*|дважды|ошибоч\w*|оспор\w*|лишн\w*|куда делись|куда пропали)\b',
    'paid': r'\b(?:пополн\w*|оплат\w*|зачис\w*|чек\w*|квитанц\w*|терминал\w*|платеж\w*|перевел\w*)\b',
    'missing': r'\b(?:не (?:приш\w*|поступ\w*|дош\w*|пополн\w*|зачис\w*|вид\w*|измен\w*|появ\w*)|до сих пор)\b',
    'block': r'\b(?:заблок\w*|блокир\w*|блокиров\w*|разблок\w*|украл\w*|потерял\w*|кошелек с сим)\b',
    'stop': r'\b(?:отключ\w*|убер\w*|отмени\w*|выключ\w*|откаж\w*|отказ\w*|отпис\w*|деактив\w*)\b',
    'add': r'\b(?:подключ\w*|докуп\w*|добав\w*|активир\w*|включ\w*|обещан\w* платеж\w*)\b',
    'service': r'\b(?:услуг\w*|опци\w*|подписк\w*|гудок\w*|переадрес\w*)\b',
    'travel': r'\b(?:роуминг\w*|поездк\w*|уезжа\w*|за границ\w*|за рубеж\w*|за предел\w*|друг\w* (?:регион\w*|стран\w*|област\w*)|международ\w*)\b',
    'modem': r'\b(?:apn|модем\w*|роутер\w*|ноутбук\w*|разда\w*|точк\w* доступ\w*)\b',
    'date': r'\b(?:когда|дат[ауые]|какого числа|какой день|ближайш\w*|следующ\w*|очередн\w*)\b',
    'units': r'\b(?:гиг\w*|гб|мб|мегаб\w*|минут\w*|пакет\w*|смс|лимит\w*|трафик\w*)\b',
    'remaining': r'\b(?:сколько|остал\w*|остат\w*|законч\w*|исчерпа\w*|хват\w*|израсход\w*|доступ\w*)\b',
    'funds': r'\b(?:баланс\w*|денег|деньг\w*|счет\w*|рубл\w*|средств\w*|долг\w*)\b',
}
PATTERNS = {k: re.compile(v) for k, v in DOMAIN.items()}
PAIRS = [('data','down'),('data','slow'),('radio','down'),('plan','current'),('plan','change'),
         ('charge','dispute'),('paid','missing'),('paid','funds'),('stop','service'),('add','service'),
         ('add','units'),('travel','radio'),('travel','data'),('charge','date'),('units','remaining'),
         ('funds','remaining'),('plan','date'),('stop','units')]

def normalize(text):
    return ' '.join(re.findall(r'\w+', text.casefold().replace('ё','е')))

def domain_rows(texts):
    result = []
    for raw in texts:
        text = normalize(raw)
        found = {name for name, pattern in PATTERNS.items() if pattern.search(text)}
        row = dict.fromkeys(found, 1)
        row.update({a + ':' + b: 1 for a,b in PAIRS if {a,b} <= found})
        result.append(row)
    return result

def prefix_words(text):
    return ' '.join(w[:5] for w in normalize(text).split())

SPECS = {'previous': (False, 0, 8), 'prefix': (True, 0, 8),
         'domain-low': (True, .18, 8), 'domain-mid': (True, .35, 8),
         'domain-high': (True, .65, 8), 'domain-c2': (True, .35, 2),
         'domain-c20': (True, .35, 20)}

def pipeline(name):
    prefix, scale, c = SPECS[name]
    parts = [('word', TfidfVectorizer(token_pattern=r'(?u)\b\w+\b', ngram_range=(1,2))),
             ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(2,5)))]
    weights = {}
    if prefix:
        parts.append(('prefix', TfidfVectorizer(preprocessor=prefix_words, token_pattern=r'(?u)\b\w+\b', ngram_range=(1,2))))
        weights['prefix'] = .75
    if scale:
        parts.append(('domain', Pipeline([('tokens', FunctionTransformer(domain_rows)), ('vec', DictVectorizer())])))
        weights['domain'] = scale
    return Pipeline([('text', FeatureUnion(parts, transformer_weights=weights)),
                     ('intent', LogisticRegression(C=c, max_iter=1000))])

def split(rows, k, seed):
    return StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed).split(
        rows, [r['intent_id'] for r in rows], [r['group_id'] for r in rows])

def predict(name, seeds, fit, val):
    samples = seeds + fit
    return pipeline(name).fit([x['text'] for x in samples], [x['intent_id'] for x in samples]).predict([x['text'] for x in val]).tolist()

def metrics(y, got):
    return {'accuracy': accuracy_score(y, got), 'macro_f1': f1_score(y, got, labels=list(range(16)), average='macro', zero_division=0)}

def pick(rows, seeds, seed):
    target = []
    results = {name: [] for name in SPECS}
    for t, v in split(rows, 3, seed):
        fit, val = [rows[i] for i in t], [rows[i] for i in v]
        target.extend(x['intent_id'] for x in val)
        for name in SPECS:
            results[name].extend(predict(name, seeds, fit, val))
    return max(SPECS, key=lambda n: (metrics(target, results[n])['accuracy'], metrics(target, results[n])['macro_f1']))

def run(rows, seeds, repetitions):
    per_repeat, selections, errors = [], Counter(), {'previous': Counter(), 'tuned': Counter()}
    for seed in repetitions:
        target = []
        got = {'previous': [], 'tuned': []}
        for t, v in split(rows, 4, seed):
            fit, val = [rows[i] for i in t], [rows[i] for i in v]
            winner = pick(fit, seeds, seed + 100)
            selections[winner] += 1
            target.extend(x['intent_id'] for x in val)
            got['previous'].extend(predict('previous', seeds, fit, val))
            got['tuned'].extend(predict(winner, seeds, fit, val))
        per_repeat.append({'random_state': seed, **{k: metrics(target, p) for k,p in got.items()}})
        for k, p in got.items():
            errors[k].update((a,b) for a,b in zip(target,p) if a != b)
    return {'rows': len(rows), 'seed_count':len(seeds), 'holdout_scored':False, 'per_repeat': per_repeat,
            'mean': {k: {m: float(np.mean([r[k][m] for r in per_repeat])) for m in ['accuracy','macro_f1']} for k in errors},
            'inner_selections': dict(selections), 'full_development_choice': pick(rows,seeds,142),
            'top_errors': {k:[{'truth':a,'prediction':b,'count':n} for (a,b),n in sc.most_common(10)] for k,sc in errors.items()}}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--seeds', type=Path, default=Path(__file__).with_name('seeds_extra.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    corpus = [json.loads(x) for x in args.corpus.read_text(encoding='utf-8').splitlines() if x.strip()]
    train = [r for r in corpus if r['split'] == 'train']
    if not train or len({r['id'] for r in corpus}) != len(corpus) or {r['group_id'] for r in train} & {r['group_id'] for r in corpus if r['split'] == 'holdout'}:
        raise ValueError('Invalid or overlapping dataset groups')
    real = {normalize(r['text']) for r in corpus}
    seeds = engine.SEEDS + [x for x in read_seeds(args.seeds) if normalize(x['text']) not in real]
    report = run(train, seeds, [42, 17, 91])
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))

if __name__ == '__main__':
    main()

