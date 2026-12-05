"""Serve the frozen v8-request-hybrid intent candidate from Dot's experiments."""

import numpy as np
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from train_experiment_v2 import pipeline, normalize
from train_generations import contrast_votes, request_words
from distributed import VECTOR, blank, state, train_shard, load_state


class DotClassifier:
    """Frozen v8 intent ensemble plus the existing SGD decision model and policy."""

    def __getstate__(self):
        state = self.__dict__.copy()
        state.pop('policy', None)  # engine.py may run as __main__, which cannot be unpickled later
        return state

    def __setstate__(self, state):
        from engine import policy_decision
        self.__dict__.update(state)
        self.policy = policy_decision

    def __init__(self, real, seeds, old_count, policy, intents):
        self.policy = policy
        self.intents = intents
        samples = seeds + real
        if not 0 < old_count <= len(seeds) or len({x['intent_id'] for x in samples}) != 16:
            raise ValueError('Expected all 16 intent classes and valid seed partition')
        old = seeds[:old_count]
        old_real = old + real
        texts = [x['text'] for x in samples]
        labels = np.asarray([x['intent_id'] for x in samples])
        weights = np.r_[np.full(len(seeds), .85), np.full(len(real), 2.)]
        self.p0 = pipeline('domain-low').fit([x['text'] for x in old_real], [x['intent_id'] for x in old_real])
        self.weighted = pipeline('domain-low').fit(texts, labels, intent__sample_weight=weights)
        self.features = clone(pipeline('domain-mid').named_steps['text'])
        self.features.transformer_list.append(('words-normalized', TfidfVectorizer(preprocessor=normalize, ngram_range=(1, 2))))
        self.features.transformer_weights['words-normalized'] = .7
        matrix = self.features.fit_transform(texts)
        self.topic = LogisticRegression(C=8, max_iter=1000).fit(matrix, labels, sample_weight=weights)
        self.svm = LinearSVC(C=1.5, random_state=42).fit(matrix, labels, sample_weight=weights)
        self.request = pipeline('domain-mid')
        self.request.named_steps['text'].transformer_list.append(('request', TfidfVectorizer(preprocessor=request_words, ngram_range=(1, 2))))
        self.request.named_steps['text'].transformer_weights['request'] = 1.15
        self.request.fit(texts, labels, intent__sample_weight=weights)
        decision_weights = train_shard(samples, state(blank()))['weights']
        decision_models = blank()
        load_state(decision_models, decision_weights)
        self.decision = decision_models[1]

    def predict(self, texts):
        if not texts:
            return []
        a = self.features.transform(texts)
        raw = self.svm.decision_function(a)
        svm = np.exp(4 * (raw - raw.max(axis=1, keepdims=True)))
        svm /= svm.sum(axis=1, keepdims=True)
        ensemble = (.25 * self.p0.predict_proba(texts) + .20 * self.weighted.predict_proba(texts)
                    + .35 * self.topic.predict_proba(a) + .20 * svm)
        hybrid = .45 * self.request.predict_proba(texts) + .55 * ensemble
        votes = np.stack([contrast_votes(text) for text in texts])
        adjusted = np.log(np.clip(hybrid, 1e-8, 1)) + 2.1 * votes
        adjusted = np.exp(adjusted - adjusted.max(axis=1, keepdims=True))
        adjusted /= adjusted.sum(axis=1, keepdims=True)
        decisions = self.decision.predict(VECTOR.transform(texts))
        result = []
        for text, probs, learned in zip(texts, adjusted, decisions):
            order = probs.argsort()[::-1]
            intent = int(order[0])
            result.append({'intentId': intent, 'decision': self.policy(intent, text, str(learned)),
                           'confidence': int(round(float(probs[intent]) * 100)),
                           'top3': [{'intentId': int(i), 'name': self.intents[int(i)], 'score': round(float(probs[i]), 3)}
                                    for i in order[:3]]})
        return result
