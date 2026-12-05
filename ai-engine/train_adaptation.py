"""Offline: compare weighted and incremental adaptation to real requests."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from threadpoolctl import threadpool_limits

from train_1000 import accepted, partition, hybrid, write
from train_experiment_v2 import metrics, normalize, pipeline, split
from train_generations import load_data, request_words, with_contrast

HERE = Path(__file__).resolve().parent
NAMES = ('fixed-v8', 'low-synth', 'real-heavy', 'incremental-2', 'incremental-5')
CLASSES = np.arange(16)

def blocks(texts, target):
    features = pipeline('domain-mid').named_steps['text']
    features.transformer_list.append(('request', TfidfVectorizer(preprocessor=request_words, ngram_range=(1, 2))))
    features.transformer_weights['request'] = 1.15
    a = features.fit_transform(texts)
    b = features.transform(target)
    return a, b

def incremental(a, b, y, old_n, new_n, seed=42):
    clf = SGDClassifier(loss='log_loss', alpha=.00025, learning_rate='constant', eta0=.04,
                        shuffle=False, random_state=seed, average=False)
    n = old_n + new_n
    rng = np.random.default_rng(seed)
    sw = np.r_[np.ones(old_n), np.full(new_n, .18)]
    for _ in range(10):
        ids = rng.permutation(n)
        clf.partial_fit(a[ids], y[ids], classes=CLASSES, sample_weight=sw[ids])
    prior = clf.predict_proba(b)
    result = {}
    # Replay a small fixed fraction of synthetic examples while adapting on real labels.
    for epoch in range(1, 6):
        replay = rng.choice(n, min(n, 32), replace=False)
        ix = rng.permutation(np.r_[np.arange(n, a.shape[0]), replay])
        weight = np.where(ix >= n, 1., sw[np.minimum(ix, n-1)] * .23)
        clf.partial_fit(a[ix], y[ix], sample_weight=weight)
        if epoch in (2,5):
            result[epoch] = .7 * clf.predict_proba(b) + .3 * prior
    return result

def predict(old, contrast, extra, fit, val, names):
    targets = [x['text'] for x in val]
    predictions = {}
    if 'fixed-v8' in names:
        predictions['fixed-v8'] = hybrid(old, contrast, fit, val)
    if not any(n != 'fixed-v8' for n in names):
        return predictions
    previous = old + contrast
    training = previous + extra + fit
    y = np.asarray([r['intent_id'] for r in training])
    a, b = blocks([r['text'] for r in training], targets)
    by_name = {}
    for key, sw, rw in [('low-synth', .12, 2.0), ('real-heavy', .22, 4.0)]:
        if key in names:
            w = np.r_[np.full(len(previous),.85), np.full(len(extra),sw), np.full(len(fit),rw)]
            by_name[key] = LogisticRegression(C=8, max_iter=1000).fit(a, y, sample_weight=w).predict_proba(b)
    if any(n.startswith('incremental') for n in names):
        tuned = incremental(a, b, y, len(previous), len(extra))
        for ep in (2,5):
            if f'incremental-{ep}' in names:
                by_name[f'incremental-{ep}'] = tuned[ep]
    predictions.update({k:with_contrast(p, targets, 2.1) for k,p in by_name.items()})
    return predictions

def score(train, old, contrast, extra, names, seeds):
    result = []
    for seed in seeds:
        labels = []
        preds = {k:[] for k in names}
        for t, v in split(train, 4, seed):
            fit, val = [train[i] for i in t], [train[i] for i in v]
            labels.extend(r['intent_id'] for r in val)
            for k, values in predict(old, contrast, extra, fit, val, names).items():
                preds[k].extend(values)
        result.append({'seed':seed, **{k:metrics(labels,p) for k,p in preds.items()}})
    return {'repeats':result,
            'mean':{k:{m:float(np.mean([r[k][m] for r in result])) for m in ('accuracy','macro_f1')} for k in names}}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--data-dir', type=Path, default=HERE)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    base, contrast = args.data_dir / 'seeds_extra.json', args.data_dir / 'seeds_contrast.json'
    train, previous, occupied, _ = partition(args.corpus, base, contrast)
    extra = accepted(train, previous, occupied, args.data_dir / 'seeds_1000.json')
    _, original, additional = load_data(args.corpus, base, contrast)
    key = {normalize(row['text']) for row in additional} - {normalize(r['text']) for r in original}
    old, new = [r for r in previous if normalize(r['text']) not in key], [r for r in previous if normalize(r['text']) in key]
    with threadpool_limits(limits=1):
        search = score(train, old, new, extra, NAMES, (42,17,91))
        print(json.dumps({'search_mean':search['mean']}, ensure_ascii=False), flush=True)
        chosen = max(NAMES[1:], key=lambda k:(search['mean'][k]['accuracy'],search['mean'][k]['macro_f1']))
        confirmation = score(train, old, new, extra, ('fixed-v8', chosen), (23,65,112))
    report = {'development_search':search, 'frozen_adaptation':chosen,
              'development_other_splits':confirmation, 'train_real':len(train),
              'seeds_prior':len(previous), 'seeds_additional':len(extra),
              'independent_test_scored':False}
    write(args.output, report)
    print(json.dumps({'frozen_adaptation':chosen, 'other_splits_mean':confirmation['mean']}, ensure_ascii=False))
if __name__ == '__main__':
    main()

