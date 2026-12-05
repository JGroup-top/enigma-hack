import asyncio
import importlib.util
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import AsyncMock, patch

import httpx

AGENT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT_DIR))
SPEC = importlib.util.spec_from_file_location('agent_main', AGENT_DIR / 'main.py')
agent = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(agent)


def events(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]


class ChatContractTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        from classifier import Classification
        self.classifier_patch = patch.object(agent, 'classify', AsyncMock(return_value=Classification(15, 'self', .9)))
        self.classifier_patch.start()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=agent.app), base_url='http://agent')

    async def asyncTearDown(self):
        await self.client.aclose()
        self.classifier_patch.stop()

    async def test_internet_demo_requires_classifier_self_and_internet_intent(self):
        from classifier import Classification
        for prediction, expected in ((Classification(1, 'self', .9), 'card'),
                                     (Classification(7, 'self', .9), 'error'),
                                     (Classification(1, 'clarify', .3), 'message')):
            with self.subTest(prediction=prediction):
                with patch.object(agent, 'INTERNET_DEMO_MODE', 'fixture'), \
                     patch.object(agent, 'classify', AsyncMock(return_value=prediction)), \
                     patch.object(agent, 'stand', AsyncMock(side_effect=RuntimeError('stand unavailable'))):
                    response = await self.client.post('/chat', headers={'Authorization': 'Bearer subscriber-1'},
                                                      json={'message': 'Не работает интернет'})
                self.assertEqual(events(response)[-1]['type'], expected)
                if expected == 'card':
                    self.assertEqual(events(response)[-1]['buttons'], [])

    async def test_internet_model_rejects_bad_amount(self):
        from classifier import Classification
        with patch.object(agent, 'INTERNET_DEMO_MODE', 'model'), \
             patch.object(agent, 'classify', AsyncMock(return_value=Classification(1, 'self', .9))), \
             patch.object(agent, 'llm', AsyncMock(return_value='Пополните на 200 ₽')):
            response = await self.client.post('/chat', headers={'Authorization': 'Bearer subscriber-1'},
                                              json={'message': 'Не работает интернет'})
        self.assertIn('Абонплата не списалась', events(response)[-2]['text'])
        self.assertNotIn('200', response.text)

    async def test_missing_authorization(self):
        response = await self.client.post('/chat', json={'message': 'Баланс?'})
        self.assertEqual(response.status_code, 422)

    async def test_status_and_message_with_request_token(self):
        calls = []

        async def stand(method, path, token, **kwargs):
            calls.append((method, path, token))
            if path == '/profile':
                return {'billing': {'balance': [{'sum': '123.45'}]}}
            return {'results': [{'title': 'Баланс', 'text': 'Данные теста'}]}

        async def llm(messages):
            return 'Ответ теста'

        with patch.object(agent, 'stand', stand), patch.object(agent, 'llm', llm):
            response = await self.client.post('/chat', headers={'Authorization': 'Bearer subscriber-1'}, json={'message': 'Баланс?', 'history': []})

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers['content-type'].startswith('text/event-stream'))
        self.assertEqual(events(response)[0]['type'], 'status')
        self.assertEqual(events(response)[-1]['type'], 'card')
        self.assertEqual(events(response)[-1]['rows'][0]['value'], '123,45 ₽')
        self.assertEqual([path for _, path, _ in calls], ['/profile'])
        self.assertTrue(all(token == 'Bearer subscriber-1' for _, _, token in calls))

    async def test_stand_failure_is_error_event(self):
        async def stand(*args, **kwargs):
            raise httpx.ReadTimeout('stand timeout')

        with patch.object(agent, 'stand', stand):
            response = await self.client.post('/chat', headers={'Authorization': 'Bearer subscriber-1'}, json={'message': 'Баланс?'})
        self.assertEqual([event['type'] for event in events(response)], ['status', 'status', 'error'])

    async def test_concurrent_requests_keep_tokens_separate(self):
        seen = []

        async def stand(method, path, token, **kwargs):
            await asyncio.sleep(0)
            seen.append((path, token))
            return {'billing': {'balance': [{'sum': 12 if token.endswith('one') else 34}]}}

        async def llm(messages):
            return 'Ответ'

        with patch.object(agent, 'stand', stand), patch.object(agent, 'llm', llm):
            responses = await asyncio.gather(*(self.client.post('/chat', headers={'Authorization': f'Bearer {token}'}, json={'message': 'Баланс?'}) for token in ('one', 'two')))
        self.assertEqual({token for _, token in seen}, {'Bearer one', 'Bearer two'})
        self.assertEqual([events(r)[-1]['rows'][0]['value'] for r in responses], ['12,00 ₽', '34,00 ₽'])


if __name__ == '__main__':
    unittest.main()
