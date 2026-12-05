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
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=agent.app), base_url='http://agent')

    async def asyncTearDown(self):
        await self.client.aclose()

    async def test_missing_authorization(self):
        response = await self.client.post('/chat', json={'message': 'Баланс?'})
        self.assertEqual(response.status_code, 422)

    async def internet_demo(self, mode, llm):
        stand = AsyncMock()
        with patch.object(agent, 'INTERNET_DEMO_MODE', mode), patch.object(agent, 'llm', llm), patch.object(agent, 'stand', stand):
            response = await self.client.post(
                '/chat',
                headers={'Authorization': 'Bearer subscriber-1'},
                json={'message': 'Не работает интернет?'},
            )
        stand.assert_not_awaited()
        self.assertEqual(response.status_code, 200)
        stream = events(response)
        self.assertEqual(stream[0]['type'], 'status')
        self.assertEqual(stream[-2]['type'], 'message')
        self.assertIn('авиарежим', stream[-2]['text'])
        self.assertEqual(stream[-1]['type'], 'card')
        self.assertEqual(stream[-1]['rows'][0]['value'], '193,01 ₽')
        self.assertEqual(stream[-1]['buttons'], [
            {'kind': 'topup', 'label': 'Пополнить на 193,01 ₽', 'amount': 193.01},
        ])
        return stream[-2]['text']

    async def test_internet_fixture_does_not_call_model(self):
        llm = AsyncMock()
        await self.internet_demo('fixture', llm)
        llm.assert_not_awaited()

    async def test_internet_model_can_generate_verified_paraphrase(self):
        explanation = 'Интернет не работает, потому что трафик закончился, а плата за тариф пока не списалась.'
        llm = AsyncMock(return_value=explanation)
        text = await self.internet_demo('model', llm)
        self.assertTrue(text.startswith(explanation))
        llm.assert_awaited_once()
        prompt = llm.await_args.args[0]
        self.assertIn('Пакет интернета исчерпан', prompt[1]['content'])
        self.assertIn('Абонентская плата не списалась', prompt[1]['content'])

    async def test_internet_model_accepts_observed_live_wording(self):
        for subject in ('Интернет-трафик', 'Интернет-пакет'):
            with self.subTest(subject=subject):
                explanation = f'{subject} исчерпан. Абонентская плата не списана.'
                text = await self.internet_demo('model', AsyncMock(return_value=explanation))
                self.assertTrue(text.startswith(explanation))

    async def test_internet_model_uses_template_for_bad_response(self):
        bad_responses = (
            'Абонплата не списалась, а пакет интернета закончился. Пополните на 200 ₽.',
            'Абонплата списалась, а пакет интернета закончился.',
            'Интернет перестал работать, потому что пакет услуг закончился, а оплата не была снята автоматически.',
            'Пакет интернета закончился.',
            '',
        )
        for answer in bad_responses:
            with self.subTest(answer=answer):
                text = await self.internet_demo('model', AsyncMock(return_value=answer))
                self.assertEqual(text, 'Абонплата не списалась, а пакет интернета закончился. '
                                       'После пополнения включите и выключите авиарежим.')

    async def test_internet_model_uses_template_on_timeout(self):
        llm = AsyncMock(side_effect=TimeoutError)
        text = await self.internet_demo('model', llm)
        self.assertTrue(text.startswith('Абонплата не списалась, а пакет интернета закончился.'))

    async def test_status_and_message_with_request_token(self):
        calls = []

        async def stand(method, path, token, **kwargs):
            calls.append((method, path, token))
            if path == '/profile':
                return {'owner': {'full_name': 'Тестовый абонент'}}
            return {'results': [{'title': 'Баланс', 'text': 'Данные теста'}]}

        async def llm(messages):
            return 'Ответ теста'

        with patch.object(agent, 'stand', stand), patch.object(agent, 'llm', llm):
            response = await self.client.post('/chat', headers={'Authorization': 'Bearer subscriber-1'}, json={'message': 'Баланс?', 'history': []})

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers['content-type'].startswith('text/event-stream'))
        self.assertEqual(events(response)[0]['type'], 'status')
        self.assertEqual(events(response)[-1]['type'], 'message')
        self.assertEqual([path for _, path, _ in calls], ['/profile', '/kb/search'])
        self.assertTrue(all(token == 'Bearer subscriber-1' for _, _, token in calls))

    async def test_stand_failure_is_error_event(self):
        async def stand(*args, **kwargs):
            raise httpx.ReadTimeout('stand timeout')

        with patch.object(agent, 'stand', stand):
            response = await self.client.post('/chat', headers={'Authorization': 'Bearer subscriber-1'}, json={'message': 'Баланс?'})
        self.assertEqual([event['type'] for event in events(response)], ['status', 'error'])

    async def test_concurrent_requests_keep_tokens_separate(self):
        seen = []

        async def stand(method, path, token, **kwargs):
            await asyncio.sleep(0)
            seen.append((path, token))
            return {'owner': {'full_name': token}} if path == '/profile' else {'results': []}

        async def llm(messages):
            return 'Ответ'

        with patch.object(agent, 'stand', stand), patch.object(agent, 'llm', llm):
            responses = await asyncio.gather(*(self.client.post('/chat', headers={'Authorization': f'Bearer {token}'}, json={'message': 'Баланс?'}) for token in ('one', 'two')))
        self.assertEqual({token for _, token in seen}, {'Bearer one', 'Bearer two'})
        self.assertTrue(all(events(response)[-1]['type'] == 'message' for response in responses))


if __name__ == '__main__':
    unittest.main()
