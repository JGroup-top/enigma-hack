import importlib.util
import json
from pathlib import Path
import unittest

import httpx


SPEC = importlib.util.spec_from_file_location('classifier', Path(__file__).resolve().parents[1] / 'classifier.py')
classifier = importlib.util.module_from_spec(SPEC)
import sys
sys.modules[SPEC.name] = classifier
SPEC.loader.exec_module(classifier)


class ClassifierTests(unittest.IsolatedAsyncioTestCase):
    def test_normalizes_engine_contract(self):
        result = classifier.normalize({'intentId': 10, 'decision': 'self', 'confidence': 83})
        self.assertEqual(result, classifier.Classification(10, 'self', .83))

    def test_rejects_unknown_labels_and_bad_scores(self):
        for payload in ({'intentId': 16, 'decision': 'self', 'confidence': 90},
                        {'intentId': True, 'decision': 'self', 'confidence': 90},
                        {'intentId': 2, 'decision': 'other', 'confidence': 90},
                        {'intentId': 2, 'decision': 'self', 'confidence': 101},
                        {'intentId': 2, 'decision': 'self', 'confidence': float('nan')}):
            with self.subTest(payload=payload):
                self.assertEqual(classifier.normalize(payload), classifier.FALLBACK)

    def test_low_confidence_clarifies(self):
        self.assertEqual(classifier.normalize({'intentId': 4, 'decision': 'handoff', 'confidence': 39}, .4),
                         classifier.Classification(4, 'clarify', .39))

    async def test_http_request_and_basic_auth(self):
        def responder(request):
            self.assertEqual(request.url.path, '/api/classify')
            self.assertEqual(json.loads(request.content), {'text': 'Баланс?'})
            self.assertTrue(request.headers['authorization'].startswith('Basic '))
            return httpx.Response(200, json={'intentId': 15, 'decision': 'self', 'confidence': 90})

        result = await classifier.classify('Баланс?', base_url='https://engine.test', username='u',
                                           password='p', transport=httpx.MockTransport(responder))
        self.assertEqual(result, classifier.Classification(15, 'self', .9))

    async def test_engine_failure_clarifies(self):
        for code in (401, 503):
            with self.subTest(code=code):
                result = await classifier.classify('Баланс?', base_url='https://engine.test', username='u',
                                                   password='p', transport=httpx.MockTransport(lambda _: httpx.Response(code)))
                self.assertEqual(result, classifier.FALLBACK)
