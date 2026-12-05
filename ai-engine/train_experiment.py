"""Compare intent models with grouped CV; opt in to a fixed holdout after selection."""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import distributed
import engine
from evaluate_corpus import metrics, choose_threshold, validation_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import LinearSVC
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.metrics import accuracy_score, f1_score

HERE = Path(__file__).resolve().parent
MODELS = ('baseline', 'aug-sgd', 'aug-logreg', 'aug-svm', 'aug-nb')

def read_seeds(path):
    examples = json.loads(path.read_text(encoding='utf-8'))
    seen = {x['text'].strip().casefold() for x in engine.SEEDS}
    for x in examples:
        key = x['text'].strip().casefold()
        if not key or key in seen or x['intent_id'] not in range(16) or x['decision'] not in ('self', 'handoff', 'clarify'):
            raise ValueError(f'Invalid or repeated synthetic example for intent {x["intent_id"]}')
        seen.add(key)
    return examples

def predict(name, extra, train, target):
    samples = engine.SEEDS + (extra if name != 'baseline' else []) + train
    trained = distributed.train_shard(samples, distributed.state(distributed.blank()))
    out = distributed.DistributedClassifier(trained['weights'], engine.policy_decision, engine.INTENTS)
    texts = [x['text'] for x in target]
    if name in ('baseline', 'aug-sgd'):
        return out.predict(texts)
    clf = {'aug-logreg': LogisticRegression(C=8, max_iter=1000),
           'aug-svm': LinearSVC(C=2, random_state=42),
           'aug-nb': ComplementNB(alpha=0.25)}[name]
    features = FeatureUnion([('word', TfidfVectorizer(token_pattern=r'(?u)\b\w+\b', ngram_range=(1, 2))),
                             ('char', TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 5)))])
    model = make_pipeline(features, clf)
    model.fit([x['text'] for x in samples], [x['intent_id'] for x in samples])
    intents = model.predict(texts)
    raw = out.models[1].predict(distributed.VECTOR.transform(texts))
    # For threshold comparisons only; SVM margins are not calibrated probabilities.
    if name == 'aug-svm':
        scores = model.decision_function(texts)
        confidence = [100 * max(0., min(1., (max(s) + 1.) / 2.)) for s in scores]
    else:
        confidence = [100 * max(row) for row in model.predict_proba(texts)]
    return [{'intentId': int(i), 'decision': engine.policy_decision(int(i), text, str(d)), 'confidence': round(c)}
            for i, d, text, c in zip(intents, raw, texts, confidence)]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--seeds', type=Path, default=HERE / 'seeds_extra.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--holdout-model', choices=MODELS)
    args = parser.parse_args()
    supplied = read_seeds(args.seeds)
    rows = [json.loads(l) for l in args.corpus.read_text(encoding='utf-8').splitlines() if l.strip()]
    # Remove synthetic copies of real rows, using text only, before any scoring.
    def normalized(text):
        return ' '.join(re.findall(r'\w+', text.casefold().replace('ё', 'е')))
    real_texts = {normalized(row['text']) for row in rows}
    extra = [x for x in supplied if normalized(x['text']) not in real_texts]
    train = [r for r in rows if r['split'] == 'train']
    holdout = [r for r in rows if r['split'] == 'holdout']
    assert len({r['id'] for r in rows}) == len(rows)
    assert not ({r['group_id'] for r in train} & {r['group_id'] for r in holdout})
    summary = {'corpus_sha256': hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
               'original_seed_count': len(engine.SEEDS), 'synthetic_seed_count': len(extra), 'synthetic_excluded_overlap': len(supplied) - len(extra),
               'synthetic_per_intent': dict(sorted(Counter(x['intent_id'] for x in extra).items())),
               'train_count': len(train), 'holdout_count': len(holdout)}
    naming_order = list(MODELS)
    y = [r['intent_id'] for r in train]
    folds = list(StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=42).split(train, y, [r['group_id'] for r in train]))
    cv_result = {}
    for model in naming_order:
        truth, pred, accs = [], [], []
        for fit, val in folds:
            target = [train[i] for i in val]
            predictions = predict(model, extra, [train[i] for i in fit], target)
            expected = [r['intent_id'] for r in target]
            got = [p['intentId'] for p in predictions]
            accs.append(accuracy_score(expected, got))
            truth.extend(expected)
            pred.extend(got)
        cv_result[model] = {'accuracy': accuracy_score(truth, pred), 'macro_f1': f1_score(truth, pred, labels=list(range(16)), average='macro', zero_division=0), 'fold_accuracy': accs}
    selected = max(naming_order, key=lambda x: (cv_result[x]['accuracy'], cv_result[x]['macro_f1'], -naming_order.index(x)))
    summary.update({'cv': cv_result, 'selected': selected})
    if args.holdout_model:
        if selected != args.holdout_model:
            raise ValueError(f'Frozen candidate must match CV winner ({selected})')
        fit, val = validation_split(train)
        threshold = choose_threshold(val, predict(selected, extra, fit, val))
        summary['threshold_percent'] = threshold
        summary['holdout'] = metrics(holdout, predict(selected, extra, train, holdout), threshold)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in summary.items() if k != 'holdout'} | ({'holdout': {k:v for k,v in summary['holdout'].items() if k != 'confusion_matrix'}} if 'holdout' in summary else {}), ensure_ascii=False))
if __name__ == '__main__':
    main()

