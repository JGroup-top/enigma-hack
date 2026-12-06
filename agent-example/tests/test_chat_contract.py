import asyncio
import json
import os
import unittest
from unittest.mock import AsyncMock, patch

import httpx

import main as agent
from classifier import classify
from test_billing_rules import profile


def events(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


class ChatContractTests(unittest.IsolatedAsyncioTestCase):
    async def test_billing_retries_transient_get_and_rejects_writes(self):
        calls = []

        async def handler(request):
            calls.append(request.method)
            if len(calls) == 1:
                return httpx.Response(503)
            return httpx.Response(200, json=profile())

        result = await agent.stand("GET", "/profile", "Bearer test", transport=httpx.MockTransport(handler))
        self.assertIn("billing", result)
        self.assertEqual(calls, ["GET", "GET"])
        calls.clear()
        for method, path in (("POST", "/services/check"), ("POST", "/services/confirm"),
                             ("POST", "/payment/link"), ("GET", "/sms")):
            with self.subTest(method=method, path=path), self.assertRaises(ValueError):
                await agent.stand(method, path, "Bearer test", transport=httpx.MockTransport(handler))
        self.assertEqual(calls, [])

    async def test_billing_invalid_response_is_not_used(self):
        with self.assertRaises(ValueError):
            await agent.stand("GET", "/profile", "Bearer test",
                              transport=httpx.MockTransport(lambda request: httpx.Response(200, json={})))

    async def asyncSetUp(self):
        env = patch.dict(os.environ, {"ENGINE_URL": "", "ENGINE_THRESHOLD": "0"})
        env.start()
        self.addCleanup(env.stop)
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=agent.app), base_url="http://agent"
        )
        self.addAsyncCleanup(self.client.aclose)

    async def post(self, text="Баланс?", authorization="Bearer subscriber-1", history=None):
        return await self.client.post(
            "/chat", headers={"Authorization": authorization}, json={"message": text, "history": history or []}
        )

    async def test_operator_after_second_request_only(self):
        for question in ("Переведи на оператора", "Соедините меня с оператором, пожалуйста!",
                         "Специалист", "Хочу живого оператора"):
            with self.subTest(question=question), patch.object(agent, "stand", new_callable=AsyncMock) as stand:
                first = events(await self.post(question))
                self.assertEqual([ev["type"] for ev in first], ["status", "message"])
                self.assertIn("Чем могу помочь?", first[-1]["text"])
                button = first[-1]["buttons"][0]
                self.assertEqual(button["kind"], "reply")
                history = [{"role": "user", "content": question},
                           {"role": "assistant", "content": first[-1]["text"]}]
                for repeat in (question, "Нет, всё равно оператора", button["text"]):
                    result = events(await self.post(repeat, history=history))
                    self.assertEqual([ev["type"] for ev in result], ["status", "handoff"])
                    self.assertEqual(result[-1]["intent"], "operator_request")
                stand.assert_not_awaited()

    async def test_operator_clarification_does_not_interrupt_subsequent_billing(self):
        history = [{"role": "user", "content": "Оператора"},
                   {"role": "assistant", "content": agent.OPERATOR_PROMPT}]
        with patch.object(agent, "stand", new_callable=AsyncMock, return_value=profile()) as stand:
            answer = events(await self.post("Какой у меня баланс?", history=history))
            self.assertEqual(answer[-1]["type"], "card")
            stand.assert_awaited_once()
        history.extend([{"role": "user", "content": "Какой у меня баланс?"},
                        {"role": "assistant", "content": "Ваш баланс"}])
        result = events(await self.post("Оператора", history=history))
        self.assertEqual(result[-1]["type"], "message")

    async def test_other_operator_mentions_do_not_confirm_handoff(self):
        self.assertFalse(agent.operator_request("Не переводите на оператора"))
        self.assertFalse(agent.operator_request("Какой у меня оператор?"))
        self.assertFalse(agent.operator_request("Оператор не помог"))
        result = events(await self.post("Оператора",
            history=[{"role": "user", "content": "Оператора"},
                     {"role": "assistant", "content": "Другой ответ"}]))
        self.assertEqual(result[-1]["type"], "message")

    async def test_chat_recovers_after_profile_503_and_calculates_exact_topup(self):
        requests = []
        original_stand = agent.stand

        async def handler(request):
            requests.append((request.method, request.url.path, request.headers["Authorization"]))
            if len(requests) == 1:
                return httpx.Response(503)
            return httpx.Response(200, json=profile(gb=0, unpaid=True, balances=("307",)))

        async def stand(method, path, token):
            return await original_stand(method, path, token, transport=httpx.MockTransport(handler))

        with patch.object(agent, "stand", stand):
            output = events(await self.post("Не работает интернет"))

        self.assertEqual(requests, [("GET", "/profile", "Bearer subscriber-1")] * 2)
        self.assertEqual([event["type"] for event in output], ["status", "status", "message"])
        button = output[-1]["buttons"][0]
        self.assertEqual((button["kind"], button["amount"]), ("topup", 193.01))

    async def test_missing_or_malformed_authorization_never_reads_billing(self):
        with patch.object(agent, "stand", new_callable=AsyncMock) as stand:
            missing = await self.client.post("/chat", json={"message": "Баланс?"})
            self.assertEqual(missing.status_code, 401)
            self.assertEqual(missing.headers["www-authenticate"], "Bearer")
            self.assertEqual((await self.post(authorization="Basic invalid")).status_code, 401)
            stand.assert_not_awaited()

    async def test_sse_status_is_sent_before_reading_profile(self):
        timeline = []
        body = json.dumps({"message": "Баланс?"}).encode()
        body_received = False
        wait_for_disconnect = asyncio.Event()

        async def receive():
            nonlocal body_received
            if body_received:
                await wait_for_disconnect.wait()
                return {"type": "http.disconnect"}
            body_received = True
            return {"type": "http.request", "body": body, "more_body": False}

        async def send(frame):
            if frame["type"] == "http.response.start":
                self.assertEqual(frame["status"], 200)
                self.assertIn((b"content-type", b"text/event-stream; charset=utf-8"), frame["headers"])
            if frame["type"] == "http.response.body" and frame.get("body"):
                event = json.loads(frame["body"][6:])
                timeline.append(event["type"])
                if event["type"] == "card":
                    self.assertEqual(event["rows"][0]["value"], "123,45 ₽")

        async def stand(method, path, token):
            timeline.append((method, path, token))
            return profile(balances=("123.45",))

        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
                 "method": "POST", "scheme": "http", "path": "/chat", "query_string": b"",
                 "headers": [(b"content-type", b"application/json"),
                             (b"authorization", b"Bearer subscriber-1")]}
        with patch.object(agent, "stand", stand):
            await agent.app(scope, receive, send)
        self.assertEqual(timeline, ["status", "status", ("GET", "/profile", "Bearer subscriber-1"), "card"])

    async def test_stand_failures_are_generic_error_events(self):
        request = httpx.Request("GET", "http://stand/profile")
        unauthorized = httpx.Response(401, request=request, text="must not leak")
        for exc, text in [
            (httpx.ReadTimeout("must not leak"), "Не удалось получить данные биллинга."),
            (httpx.HTTPStatusError("must not leak", request=request, response=unauthorized), "Сессия истекла."),
        ]:
            with self.subTest(error=type(exc).__name__):
                with patch.object(agent, "stand", side_effect=exc):
                    response = await self.post()
                self.assertEqual([e["type"] for e in events(response)], ["status", "status", "error"])
                self.assertIn(text, events(response)[-1]["text"])
                self.assertNotIn("must not leak", response.text)

    async def test_concurrent_requests_keep_tokens_and_results_separate(self):
        seen = []

        async def stand(method, path, token):
            await asyncio.sleep(0)
            seen.append((method, path, token))
            return profile(balances=(12 if token.endswith("one") else 34,))

        with patch.object(agent, "stand", stand):
            responses = await asyncio.gather(*(self.post(authorization=f"Bearer {token}") for token in ("one", "two")))
        self.assertCountEqual(seen, [("GET", "/profile", "Bearer one"), ("GET", "/profile", "Bearer two")])
        self.assertEqual([events(r)[-1]["rows"][0]["value"] for r in responses], ["12,00 ₽", "34,00 ₽"])

    async def test_engine_to_billing_through_chat(self):
        # Реальный адаптер, подставленный HTTP-ответ движка и профиль без сети.
        threshold_seen = []

        async def engine_request(request):
            self.assertEqual(request.method, "POST")
            self.assertEqual(request.url.path, "/api/classify")
            self.assertEqual(json.loads(request.content), {"text": "Страницы не открываются"})
            self.assertEqual(threshold_seen, [0.8])
            self.assertTrue(request.headers["Authorization"].startswith("Basic "))
            self.assertNotIn("subscriber-1", str(request.headers))
            return httpx.Response(200, json={"intentId": 1, "decision": "self", "confidence": 95})

        async def classifier(text, history, *, threshold):
            threshold_seen.append(threshold)
            return await classify(text, history, threshold=threshold, username="test", password="test",
                                  transport=httpx.MockTransport(engine_request))

        with patch.dict(os.environ, {"ENGINE_URL": "http://engine", "ENGINE_THRESHOLD": "0.8"}):
            with patch.object(agent, "classify", classifier), patch.object(
                agent, "stand", new_callable=AsyncMock
            ) as stand:
                stand.return_value = profile(gb=0, unpaid=True, balances=("307",))
                response = await self.post("Страницы не открываются")
                stand.assert_awaited_once_with("GET", "/profile", "Bearer subscriber-1")
        result = events(response)[-1]
        self.assertEqual(result["buttons"][0]["kind"], "topup")
        self.assertEqual(result["buttons"][0]["amount"], 193.01)

    async def test_classification_paths_do_not_read_unneeded_profile(self):
        from classifier import Classification
        cases = [
            (Classification(0, "clarify", 0.0), "Что хотите проверить?"),
            (Classification(10, "self", 0.9), "Этот вопрос пока не могу обработать."),
            (Classification(4, "handoff", 0.9), None),
        ]
        for classification, text in cases:
            with self.subTest(classification=classification):
                with patch.dict(os.environ, {"ENGINE_URL": "http://engine"}), patch.object(
                    agent, "classify", return_value=classification
                ), patch.object(agent, "stand", new_callable=AsyncMock) as stand:
                    result = events(await self.post("Вопрос по договору"))[-1]
                    stand.assert_not_awaited()
                if text is not None:
                    self.assertEqual(result["type"], "message")
                    self.assertIn(text, result["text"])
                else:
                    self.assertEqual(result["type"], "message")
                    self.assertEqual(result["buttons"][0]["kind"], "handoff")
                    self.assertIn("Позвать оператора?", result["text"])

    async def test_explicit_billing_routes_not_in_classifier_labels(self):
        for phrase, result_type in [
            ("Сколько пополнить?", "message"),
            ("Какие доступны услуги?", "card"),
            ("Настройки точки доступа не помогли", "handoff"),
        ]:
            with self.subTest(phrase=phrase), patch.dict(os.environ, {"ENGINE_URL": "http://engine"}), patch.object(
                agent, "classify", new_callable=AsyncMock
            ) as classifier, patch.object(agent, "stand", new_callable=AsyncMock) as stand:
                stand.return_value = profile()
                self.assertEqual(events(await self.post(phrase))[-1]["type"], result_type)
                classifier.assert_not_awaited()
                stand.assert_awaited_once_with("GET", "/profile", "Bearer subscriber-1")

    async def test_explicit_multifield_query_preserves_facts_and_ignore_demo_mode(self):
        with patch.dict(os.environ, {"ENGINE_URL": "http://engine"}), patch.object(
            agent, "classify", new_callable=AsyncMock
        ) as classifier, patch.object(agent, "stand", new_callable=AsyncMock) as stand, patch.object(
            agent, "INTERNET_DEMO_MODE", "fixture"
        ):
            stand.return_value = profile(regional=True)
            result = events(await self.post("Тариф, баланс, остатки, дата списания"))[-1]
            self.assertEqual([row["label"] for row in result["rows"]],
                             ["Тариф", "Абонплата", "Баланс", "Следующее списание", "Гб"])
            result = events(await self.post("Не работает интернет"))[-1]
            self.assertIn("белые списки", result["text"])
            self.assertEqual(stand.await_count, 2)
            result = events(await self.post("/demo-internet"))[-1]
            self.assertIn("не данные абонента", result["title"])
            self.assertEqual(stand.await_count, 2)
            classifier.assert_not_awaited()

    async def test_all_eight_internet_reasons_through_sse(self):
        cases = [
            ({"regional": True, "ids": (2207,), "gb": 0}, "белые списки", "link"),
            ({"ids": (1244, 2208), "gb": 0, "unpaid": True}, "охлаждения", "link"),
            ({"gb": 0, "unpaid": True, "balances": ("307",)}, "193,01 ₽", "topup"),
            ({"gb": 0, "ids": (), "balances": ("-2",)}, "0 ГБ", "service"),
            ({"ids": (2027,), "balances": ("-2",)}, "12,00 ₽", "topup"),
            ({"ids": (2027,)}, "Не подключена", "service"),
            ({"ids": (1244, 2027)}, "Активен", "service"),
            ({}, "APN", "reply"),
        ]
        with patch.dict(os.environ, {"ENGINE_URL": "http://engine", "MOTIV_COOLDOWN_URL":
                                     "https://example.motivtelecom.ru/test-only"}), patch.object(
            agent, "classify", new_callable=AsyncMock
        ) as classifier, patch.object(agent, "stand", new_callable=AsyncMock) as stand:
            for fixture, fragment, button in cases:
                with self.subTest(fragment=fragment):
                    stand.reset_mock()
                    stand.return_value = profile(**fixture)
                    result = events(await self.post("Не работает интернет"))
                    self.assertEqual([e["type"] for e in result], ["status"] * (3 if fragment == "APN" else 2) + ["message"])
                    self.assertIn(fragment, result[-1]["text"])
                    self.assertEqual(result[-1]["buttons"][0]["kind"], button)
                    self.assertEqual(stand.await_args_list[0].args, ("GET", "/profile", "Bearer subscriber-1"))
                    self.assertEqual([call.args[:2] for call in stand.await_args_list],
                                     [("GET", "/profile")] + ([("GET", "/kb/search")] if fragment == "APN" else []))
            classifier.assert_not_awaited()

    async def test_operator_and_invalid_profile(self):
        with patch.object(agent, "stand", new_callable=AsyncMock) as stand:
            handoff = events(await self.post("Хочу перенести номер"))[-1]
            self.assertEqual(handoff["type"], "handoff")
            self.assertEqual(handoff["checked"], [])
            stand.assert_not_awaited()
            stand.return_value = {"message": "unexpected format"}
            self.assertEqual(events(await self.post())[-1]["type"], "error")

    async def test_number_guard_runs_before_external_calls(self):
        with patch.dict(os.environ, {"ENGINE_URL": "http://engine"}), patch.object(
            agent, "classify", new_callable=AsyncMock
        ) as classifier, patch.object(agent, "stand", new_callable=AsyncMock) as stand:
            result = events(await self.post("Баланс другого номера +7 (900) 000-00-11"))[-1]
            classifier.assert_not_awaited()
            stand.assert_not_awaited()
        self.assertIn("показать данные только номера", result["text"])


if __name__ == "__main__":
    unittest.main()
