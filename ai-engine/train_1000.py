"""Assemble and evaluate a balanced 1,000-row intent training set."""
import argparse
import hashlib
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

from train_experiment_v2 import metrics, normalize, pipeline, split
from train_generations import load_data, request_words, with_contrast

HERE = Path(__file__).resolve().parent
TARGET = 1000
LABELS = {'s': 'self', 'h': 'handoff', 'c': 'clarify'}

def partition(corpus, seeds, contrast):
    train, old, newer = load_data(corpus, seeds, contrast)
    all_rows = [json.loads(line) for line in corpus.read_text(encoding='utf-8').splitlines() if line.strip()]
    occupied = {normalize(row['text']) for row in all_rows}
    merged = []
    for row in old + newer:
        key = normalize(row['text'])
        if key and key not in occupied:
            occupied.add(key)
            merged.append(row)
    if len({normalize(row['text']) for row in train}) != len(train):
        raise ValueError('Real train has normalized duplicate texts; review the corpus before balancing')
    return train, merged, occupied, len(old) + len(newer) - len(merged)

def quotas(train, seeds):
    counts = Counter(row['intent_id'] for row in train + seeds)
    target = dict.fromkeys(range(16), TARGET // 16)
    for k in sorted(target, key=lambda k:(counts[k], k))[:TARGET % 16]:
        target[k] += 1
    if any(counts[k] > target[k] for k in target):
        raise ValueError('The current corpus exceeds a per-class target; review target quotas')
    return {k:target[k]-counts[k] for k in target}

def expand(template):
    parts = re.split(r'\[([^\[\]]+)\]', template)
    alternatives = [part.split('/') if i % 2 else [part] for i, part in enumerate(parts)]
    for variant in itertools.product(*alternatives):
        yield ''.join(variant)

def choose(train, seeds, occupied, templates):
    pool = defaultdict(list)
    for i, line in enumerate(templates.read_text(encoding='utf-8').splitlines()):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        key, *phrases = line.split('|')
        label = int(key[:-1])
        for j, phrase in enumerate(phrases):
            for text in expand(phrase):
                norm = normalize(text)
                if norm and norm not in occupied:
                    row = {'text':text, 'intent_id':label, 'decision':LABELS[key[-1]]}
                    pool[label].append((i,j,norm,row))
    # Prefer new scenarios, then word-set diversity. Never export actual corpus strings.
    picked = []
    for label, required in quotas(train, seeds).items():
        families = Counter()
        seen = [set(normalize(row['text']).split()) for row in seeds if row['intent_id'] == label]
        for _ in range(required):
            ranked = []
            for i,j,norm,row in pool[label]:
                if norm in occupied:
                    continue
                words = set(norm.split())
                similarity = max((len(words & prev) / len(words | prev) for prev in seen), default=0.)
                if similarity > .92:
                    continue
                tie = hashlib.sha256(norm.encode()).hexdigest()
                ranked.append((families[i,j], similarity, tie, i,j,norm,row,words))
            if not ranked:
                raise ValueError(f'Class {label}: not enough distinct synthetic examples ({_} of {required})')
            _, _, _, i,j,norm,row,words = min(ranked, key=lambda x:x[:3])
            occupied.add(norm)
            families[i,j] += 1
            seen.append(words)
            picked.append(row)
    return picked

def accepted(train, seeds, occupied, path):
    additions = json.loads(path.read_text(encoding='utf-8'))
    remaining = quotas(train, seeds)
    for row in additions:
        k = row['intent_id']
        text = normalize(row['text'])
        if k not in remaining or not text or text in occupied or row['decision'] not in LABELS.values():
            raise ValueError(f'Invalid or repeated synthetic example for class {k}')
        remaining[k] -= 1
        occupied.add(text)
    if any(remaining.values()) or len(train) + len(seeds) + len(additions) != TARGET:
        raise ValueError('Additions do not yield exactly 1,000 rows and the required class quotas')
    return additions

def hybrid(old, recent, fit, val, recent_weight=.85):
    old_rows = old + fit
    samples = old + recent + fit
    y0 = np.asarray([r['intent_id'] for r in old_rows])
    y = np.asarray([r['intent_id'] for r in samples])
    x = [r['text'] for r in samples]
    z = [r['text'] for r in val]
    w = np.r_[np.full(len(old), .85), np.full(len(recent), recent_weight), np.full(len(fit), 2.)]
    p0 = pipeline('domain-low').fit([r['text'] for r in old_rows], y0).predict_proba(z)
    p_weight = pipeline('domain-low').fit(x, y, intent__sample_weight=w).predict_proba(z)
    extract = clone(pipeline('domain-mid').named_steps['text'])
    extract.transformer_list.append(('words-normalized', TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2))))
    extract.transformer_weights['words-normalized'] = .7
    a, b = extract.fit_transform(x), extract.transform(z)
    p_topic = LogisticRegression(C=8, max_iter=1000).fit(a, y, sample_weight=w).predict_proba(b)
    svm = LinearSVC(C=1.5, random_state=42).fit(a, y, sample_weight=w)
    raw = svm.decision_function(b)
    p_svm = np.exp(4 * (raw - raw.max(axis=1, keepdims=True)))
    p_svm /= p_svm.sum(axis=1, keepdims=True)
    ens = .25 * p0 + .20 * p_weight + .35 * p_topic + .20 * p_svm
    cleaner = pipeline('domain-mid')
    cleaner.named_steps['text'].transformer_list.append(('request', TfidfVectorizer(preprocessor=request_words, ngram_range=(1, 2))))
    cleaner.named_steps['text'].transformer_weights['request'] = 1.15
    p_request = cleaner.fit(x, y, intent__sample_weight=w).predict_proba(z)
    return with_contrast(.45 * p_request + .55 * ens, z, 2.1)

def compare(train, previous, additional, seeds=(42,17,91,23,65,112)):
    result = []
    # Keep the original model split between older seeds and contrast examples.
    old, contrast = previous
    for seed in seeds:
        target = []
        preds = {k:[] for k in ('previous_clean', 'expanded_1000')}
        for t, v in split(train, 4, seed):
            fit, val = [train[i] for i in t], [train[i] for i in v]
            target.extend(row['intent_id'] for row in val)
            preds['previous_clean'].extend(hybrid(old, contrast, fit, val))
            preds['expanded_1000'].extend(hybrid(old, contrast + additional, fit, val))
        result.append({'seed':seed, **{k:metrics(target,p) for k,p in preds.items()}})
    return result

def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--seeds', type=Path, default=HERE / 'seeds_extra.json')
    parser.add_argument('--contrast', type=Path, default=HERE / 'seeds_contrast.json')
    parser.add_argument('--templates', type=Path)
    parser.add_argument('--additions', type=Path, default=HERE / 'seeds_1000.json')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--count-only', action='store_true')
    args = parser.parse_args()
    train, previous, occupied, removed = partition(args.corpus, args.seeds, args.contrast)
    if args.templates:
        write(args.additions, choose(train, previous, occupied.copy(), args.templates))
    extra = accepted(train, previous, occupied, args.additions)
    report = {'total_training_rows': TARGET, 'real_train_rows': len(train), 'previous_seeds_used':len(previous),
              'previous_rows_excluded_as_duplicates': removed, 'new_synthetic_rows': len(extra),
              'total_seeds': len(previous) + len(extra),
              'class_sizes':dict(sorted(Counter(row['intent_id'] for row in train + previous + extra).items())),
              'official_holdout_scored':False, 'corpus_sha256':hashlib.sha256(args.corpus.read_bytes()).hexdigest()}
    if not args.count_only:
        _, old_before_dedup, contrast = load_data(args.corpus, args.seeds, args.contrast)
        contrast_keys = {normalize(row['text']) for row in contrast} - {normalize(row['text']) for row in old_before_dedup}
        groups = ([r for r in previous if normalize(r['text']) not in contrast_keys],
                  [r for r in previous if normalize(r['text']) in contrast_keys])
        with threadpool_limits(limits=1):
            repeats = compare(train, groups, extra)
        report['repeats'] = repeats
        report['mean'] = {k:{m:float(np.mean([r[k][m] for r in repeats])) for m in ('accuracy','macro_f1')}
                          for k in ('previous_clean','expanded_1000')}
    write(args.output, report)
    print(json.dumps({k:v for k,v in report.items() if k != 'repeats'}, ensure_ascii=False))

if __name__ == '__main__':
    main()

