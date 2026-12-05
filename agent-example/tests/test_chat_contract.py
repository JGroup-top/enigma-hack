import asyncio
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import httpx

import main as agent
from ai_support.support_scope import DEFAULT_REPLY
from classifier import FALLBACK, Classification, classify, normalize
from test_billing_rules import profile


MODEL_TOPUP_REPLY = (
    "Интернет-пакет исчерпан, а абонплата не списалась. "
    "На балансе {BALANCE}, а абонплата составляет {FEE}. "
    "Поэтому пополните баланс минимум на {TOPUP}. После пополнения включите и выключите авиарежим."
)


def events(response):
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


class ChatContractTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        env = patch.dict(os.environ, {"ENGINE_URL": "", "ENGINE_THRESHOLD": "0"})
        env.start()
        self.addCleanup(env.stop)
        settings = patch.multiple(agent, model=SimpleNamespace(configured=False), INTERNET_DEMO_MODE="")
        settings.start()
        self.addCleanup(settings.stop)
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=agent.app), base_url="http://agent"
        )
        self.addAsyncCleanup(self.client.aclose)

    async def post(self, text="Баланс?", authorization="Bearer subscriber-1"):
        return await self.client.post(
            "/chat", headers={"Authorization": authorization}, json={"message": text, "history": []}
        )

    async def test_missing_or_malformed_authorization_never_reads_billing(self):
        with patch.object(agent, "stand", new_callable=AsyncMock) as stand:
            missing = await self.client.post("/chat", json={"message": "Баланс?"})
            self.assertEqual(missing.status_code, 422)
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
        async def engine_request(request):
            self.assertEqual(request.method, "POST")
            self.assertEqual(request.url.path, "/api/classify")
            self.assertEqual(json.loads(request.content), {"text": "Страницы не открываются"})
            self.assertTrue(request.headers["Authorization"].startswith("Basic "))
            self.assertNotIn("subscriber-1", str(request.headers))
            return httpx.Response(200, json={"intentId": 1, "decision": "self", "confidence": 95})

        async def classifier(text, history, *, threshold):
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

    async def test_unpaid_internet_uses_verified_model_text_and_live_amount(self):
        bill_profile = profile(gb=0, unpaid=True, balances=("120",))
        bill_profile["roaming"]["tariff"]["constructor"]["abon"] = "313"
        with patch.object(agent, "INTERNET_DEMO_MODE", ""), patch.object(
            agent, "model", SimpleNamespace(configured=True)
        ), patch.object(agent, "stand", AsyncMock(return_value=bill_profile)) as stand, patch.object(
            agent, "llm", AsyncMock(return_value=MODEL_TOPUP_REPLY)
        ) as model:
            stream = events(await self.post("Не работает интернет"))
        stand.assert_awaited_once_with("GET", "/profile", "Bearer subscriber-1")
        model.assert_awaited_once()
        prompt = json.dumps(model.await_args.args[0], ensure_ascii=False)
        self.assertIn("Пакет интернета исчерпан", prompt)
        for placeholder in ("{BALANCE}", "{FEE}", "{TOPUP}"):
            self.assertIn(placeholder, prompt)
        for private_value in ("subscriber-1", "120", "313", "193,01", "Не работает интернет"):
            self.assertNotIn(private_value, prompt)
        self.assertEqual(stream[-2], {"type": "status", "label": "Формулирую ответ…"})
        self.assertEqual(
            stream[-1]["text"],
            "Интернет-пакет исчерпан, а абонплата не списалась. "
            "На балансе 120,00 ₽, а абонплата составляет 313,00 ₽. "
            "Поэтому пополните баланс минимум на 193,01 ₽. После пополнения включите и выключите авиарежим.",
        )
        self.assertEqual(stream[-1]["buttons"], agent.Billing(bill_profile).internet()["buttons"])
        self.assertEqual(stream[-1]["buttons"][0]["amount"], 193.01)

    async def test_unpaid_internet_keeps_billing_response_when_model_fails(self):
        bill_profile = profile(gb=0, unpaid=True, balances=("317",))
        invalid_replies = (
            MODEL_TOPUP_REPLY.replace("{TOPUP}", "200 ₽"),
            MODEL_TOPUP_REPLY.replace("{TOPUP}", "{BALANCE}"),
            MODEL_TOPUP_REPLY.replace("{FEE}", ""),
        )
        models = [AsyncMock(return_value=reply) for reply in invalid_replies] + [AsyncMock(side_effect=TimeoutError)]
        for model in models:
            with self.subTest(model=model), patch.object(agent, "INTERNET_DEMO_MODE", ""), patch.object(
                agent, "model", SimpleNamespace(configured=True)
            ), patch.object(agent, "stand", AsyncMock(return_value=bill_profile)), patch.object(agent, "llm", model):
                result = events(await self.post("Не работает интернет"))[-1]
            model.assert_awaited_once()
            self.assertEqual(result, agent.Billing(bill_profile).internet())

    async def test_unpaid_internet_preserves_payment_floor_and_limit(self):
        for limit in ("0.50", "15000"):
            bill_profile = profile(gb=0, unpaid=True, balances=("500",))
            bill_profile["payment_limit"]["left_rub"] = limit
            with self.subTest(limit=limit), patch.object(agent, "model", SimpleNamespace(configured=True)), patch.object(
                agent, "stand", AsyncMock(return_value=bill_profile)
            ), patch.object(agent, "llm", new_callable=AsyncMock) as model:
                result = events(await self.post("Не работает интернет"))[-1]
            model.assert_not_awaited()
            self.assertEqual(result, agent.Billing(bill_profile).internet())

    async def test_cooldown_diagnosis_does_not_call_explanation_model(self):
        bill_profile = profile(ids=(2207,), gb=0, unpaid=True)
        with patch.object(agent, "INTERNET_DEMO_MODE", ""), patch.object(
            agent, "model", SimpleNamespace(configured=True)
        ), patch.object(agent, "stand", AsyncMock(return_value=bill_profile)), patch.object(
            agent, "llm", new_callable=AsyncMock
        ) as model:
            result = events(await self.post("Не работает интернет"))[-1]
        model.assert_not_awaited()
        self.assertIn("период охлаждения", result["text"])
        self.assertNotIn("topup", {button["kind"] for button in result["buttons"]})

    async def test_uncertain_internet_can_use_model_then_run_billing(self):
        question = "Со вчерашнего вечера вообще ничего не грузит"

        async def low_confidence_prediction(text, history, *, threshold):
            return normalize({"intentId": 1, "decision": "self", "confidence": 32}, threshold)

        with patch.dict(os.environ, {"ENGINE_URL": "http://engine", "ENGINE_THRESHOLD": "0.6"}), patch.object(
            agent, "model", SimpleNamespace(configured=True)
        ), patch.object(
            agent, "classify", low_confidence_prediction
        ), patch.object(
            agent, "llm", AsyncMock(side_effect=["internet", MODEL_TOPUP_REPLY])
        ) as model, patch.object(
            agent, "stand", AsyncMock(return_value=profile(gb=0, unpaid=True, balances=("307",)))
        ) as stand:
            result = events(await self.post(question))[-1]
        self.assertEqual(model.await_count, 2)
        route_prompt, reply_prompt = [call.args[0] for call in model.await_args_list]
        self.assertEqual(route_prompt[-1], {"role": "user", "content": question})
        self.assertNotIn(question, json.dumps(reply_prompt, ensure_ascii=False))
        stand.assert_awaited_once_with("GET", "/profile", "Bearer subscriber-1")
        self.assertEqual(result["buttons"][0]["amount"], 193.01)

    async def test_balance_runs_model_only_when_dot_is_uncertain(self):
        for prediction, expected_calls in [
            (Classification(15, "self", 0.95), 0),
            (Classification(15, "clarify", 0.4), 1),
        ]:
            with self.subTest(prediction=prediction), patch.dict(os.environ, {"ENGINE_URL": "http://engine"}), patch.object(
                agent, "model", SimpleNamespace(configured=True)
            ), patch.object(
                agent, "classify", AsyncMock(return_value=prediction)
            ), patch.object(
                agent, "llm", AsyncMock(return_value="balance")
            ) as model, patch.object(
                agent, "stand", AsyncMock(return_value=profile(balances=("120",)))
            ) as stand:
                result = events(await self.post("Проверь баланс"))[-1]
            self.assertEqual(model.await_count, expected_calls)
            stand.assert_awaited_once_with("GET", "/profile", "Bearer subscriber-1")
            self.assertEqual(result["rows"], [{"label": "Баланс", "value": "120,00 ₽"}])

    async def test_uncertain_routing_clarifies_without_billing(self):
        ambiguous = Classification(0, "clarify", 0.4)
        cases = [
            ("Привет", ambiguous, "balance", 0),
            ("Помогите", ambiguous, "internet", 0),
            ("Баланс счёта 12345678", ambiguous, "balance", 0),
            ("Проверь баланс", FALLBACK, "balance", 0),
            ("Проверь баланс", ambiguous, "clarify", 1),
            ("Проверь баланс", ambiguous, "balance and topup", 1),
            ("Проверь баланс", ambiguous, TimeoutError(), 1),
        ]
        for question, prediction, answer, expected_calls in cases:
            model = AsyncMock(side_effect=[answer])
            with self.subTest(question=question, answer=answer), patch.dict(
                os.environ, {"ENGINE_URL": "http://engine"}
            ), patch.object(agent, "model", SimpleNamespace(configured=True)), patch.object(
                agent, "classify", AsyncMock(return_value=prediction)
            ), patch.object(agent, "llm", model), patch.object(agent, "stand", new_callable=AsyncMock) as stand:
                result = events(await self.post(question))[-1]
            self.assertEqual(model.await_count, expected_calls)
            stand.assert_not_awaited()
            self.assertEqual(result["text"], "Что хотите проверить?")

    async def test_off_topic_stays_in_chat_with_verified_model_reply(self):
        question = "Посоветуй фильм"
        wording = "Я помогаю с услугами Мотива. Задайте вопрос по тарифам, связи или списаниям."
        with patch.dict(os.environ, {"ENGINE_URL": "http://engine"}), patch.object(
            agent, "model", SimpleNamespace(configured=True)
        ), patch.object(
            agent, "classify", AsyncMock(return_value=Classification(0, "handoff", 0.8))
        ) as dot, patch.object(agent, "stand", new_callable=AsyncMock) as stand, patch.object(
            agent, "llm", AsyncMock(return_value=wording)
        ) as llm:
            stream = events(await self.post(question))
        dot.assert_not_awaited()
        stand.assert_not_awaited()
        llm.assert_awaited_once()
        self.assertNotIn(question, json.dumps(llm.await_args.args[0], ensure_ascii=False))
        self.assertEqual([event["type"] for event in stream], ["status", "message"])
        self.assertEqual(stream[-1], {"type": "message", "text": wording})

    async def test_off_topic_keeps_safe_reply_without_valid_model_output(self):
        for configured, mock in [
            (False, AsyncMock()),
            (True, AsyncMock(return_value="Вот фильм. [Ссылка](https://example.test/)")),
            (True, AsyncMock(side_effect=TimeoutError)),
        ]:
            with self.subTest(configured=configured, model=mock), patch.object(
                agent, "model", SimpleNamespace(configured=configured)
            ), patch.object(agent, "stand", new_callable=AsyncMock) as stand, patch.object(agent, "llm", mock):
                result = events(await self.post("Какая завтра погода?"))[-1]
            stand.assert_not_awaited()
            self.assertEqual(mock.await_count, int(configured))
            self.assertEqual(result, {"type": "message", "text": DEFAULT_REPLY})

    async def test_mixed_weather_and_charges_uses_billing_route(self):
        bill_profile = profile()
        bill_profile["detalization"] = {"operations": [{"name": "Абонплата", "price": "313"}]}
        with patch.dict(os.environ, {"ENGINE_URL": "http://engine"}), patch.object(
            agent, "model", SimpleNamespace(configured=True)
        ), patch.object(
            agent, "classify", AsyncMock(return_value=Classification(4, "handoff", 0.66))
        ), patch.object(agent, "stand", AsyncMock(return_value=bill_profile)) as stand, patch.object(
            agent, "llm", new_callable=AsyncMock
        ) as llm:
            result = events(await self.post("Какая погода и почему у меня списали деньги?"))[-1]
        stand.assert_awaited_once_with("GET", "/profile", "Bearer subscriber-1")
        llm.assert_not_awaited()
        self.assertEqual(result["type"], "card")
        self.assertIn("313,00 ₽", json.dumps(result, ensure_ascii=False))

    async def test_classification_paths_do_not_read_unneeded_profile(self):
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
                    result = events(await self.post("Вопрос"))[-1]
                    stand.assert_not_awaited()
                if text is not None:
                    self.assertEqual(result["type"], "message")
                    self.assertIn(text, result["text"])
                else:
                    self.assertEqual(result["type"], "handoff")
                    self.assertEqual(result["intent"], "4")
                    self.assertEqual(result["checked"], [])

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
