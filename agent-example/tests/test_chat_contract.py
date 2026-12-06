import asyncio
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import httpx

import main as agent
import routing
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

    async def post(self, text="Баланс?", authorization="Bearer subscriber-1", *, history=None):
        return await self.client.post(
            "/chat", headers={"Authorization": authorization}, json={"message": text, "history": history or []}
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
            with patch.object(routing, "classify", classifier), patch.object(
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
            routing, "classify", low_confidence_prediction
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
                routing, "classify", AsyncMock(return_value=prediction)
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
                routing, "classify", AsyncMock(return_value=prediction)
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
            routing, "classify", AsyncMock(return_value=Classification(0, "handoff", 0.8))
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
        bill_profile["detalization"] = {"operations": [
            {"name": "Абонплата", "price": "313"}, {"name": "Звонок", "price": "15"},
        ]}
        with patch.dict(os.environ, {"ENGINE_URL": "http://engine"}), patch.object(
            agent, "model", SimpleNamespace(configured=True)
        ), patch.object(
            routing, "classify", AsyncMock(return_value=Classification(4, "handoff", 0.66))
        ), patch.object(agent, "stand", AsyncMock(return_value=bill_profile)) as stand, patch.object(
            agent, "llm", new_callable=AsyncMock
        ) as llm:
            result = events(await self.post("Какая погода и почему у меня списали деньги?"))[-1]
        stand.assert_awaited_once_with("GET", "/profile", "Bearer subscriber-1")
        llm.assert_not_awaited()
        self.assertEqual(result["type"], "card")
        self.assertIn("313,00 ₽", json.dumps(result, ensure_ascii=False))

    async def test_explicit_charge_question_explains_matched_operation_and_keeps_card(self):
        question = "Почему списали 15,00 ₽?"
        bill_profile = profile()
        bill_profile["detalization"] = {"operations": [
            {"name": "Гороскоп дня", "price": "15", "date": "2026-12-01", "service_id": 2102},
            {"name": "Абонплата", "price": "500", "date": "2026-11-20"},
        ]}
        wording = "По детализации {DATE} списали {AMOUNT} за операцию «{OPERATION}»."
        with patch.dict(os.environ, {"ENGINE_URL": "http://engine"}), patch.object(
            agent, "model", SimpleNamespace(configured=True)
        ), patch.object(
            routing, "classify", AsyncMock(return_value=Classification(4, "handoff", 0.79))
        ) as dot, patch.object(agent, "stand", AsyncMock(return_value=bill_profile)) as stand, patch.object(
            agent, "llm", AsyncMock(return_value=wording)
        ) as llm:
            stream = events(await self.post(question))
        dot.assert_not_awaited()
        stand.assert_awaited_once_with("GET", "/profile", "Bearer subscriber-1")
        llm.assert_awaited_once()
        prompt = json.dumps(llm.await_args.args[0], ensure_ascii=False)
        for value in ("Гороскоп дня", "15,00", "2026-12-01", "subscriber-1"):
            self.assertNotIn(value, prompt)
        self.assertEqual(stream[-2], {
            "type": "message",
            "text": "По детализации 2026-12-01 списали 15,00 ₽ за операцию «Гороскоп дня».",
        })
        self.assertEqual(stream[-1], agent.Billing(bill_profile).charges(question))
        self.assertEqual(stream[-1]["buttons"][0]["service_id"], 2102)

    async def test_charge_explanation_preserves_billing_card_when_model_is_unusable(self):
        question = "Почему списали 15,00 ₽?"
        bill_profile = profile()
        bill_profile["detalization"] = {"operations": [{"name": "SMS", "price": "15"}]}
        for model in (AsyncMock(return_value="Списали 200 ₽ за «{OPERATION}»."),
                      AsyncMock(return_value="{DATE} списали {AMOUNT} за «{OPERATION}»."),
                      AsyncMock(side_effect=TimeoutError)):
            with self.subTest(model=model), patch.object(
                agent, "model", SimpleNamespace(configured=True)
            ), patch.object(agent, "stand", AsyncMock(return_value=bill_profile)), patch.object(agent, "llm", model):
                stream = events(await self.post(question))
            model.assert_awaited_once()
            self.assertEqual([event["type"] for event in stream], ["status", "status", "status", "card"])
            self.assertEqual(stream[-1], agent.Billing(bill_profile).charges(question))

    async def test_charge_explanation_does_not_invent_date(self):
        bill_profile = profile()
        bill_profile["detalization"] = {"operations": [{"name": "SMS", "price": "15"}]}
        with patch.object(agent, "model", SimpleNamespace(configured=True)), patch.object(
            agent, "stand", AsyncMock(return_value=bill_profile)
        ), patch.object(
            agent, "llm", AsyncMock(return_value="Списано {AMOUNT} за «{OPERATION}».")
        ) as llm:
            stream = events(await self.post("Почему списали деньги?"))
        self.assertNotIn("{DATE}", json.dumps(llm.await_args.args[0], ensure_ascii=False))
        self.assertEqual(stream[-2]["text"], "Списано 15,00 ₽ за «SMS».")

    async def test_repeated_charges_are_explained_without_guessing_count_or_dates(self):
        question = "Почему списали 15,00 ₽?"
        bill_profile = profile()
        bill_profile["detalization"] = {"operations": [
            {"name": "Гороскоп дня", "price": "15", "date": date, "service_id": 2102}
            for date in ("2026-12-04T03:00:00", "2026-12-03T03:00:00")
        ]}
        wording = "По детализации несколько раз сняли по {AMOUNT} за одну и ту же операцию «{OPERATION}»."
        with patch.object(agent, "model", SimpleNamespace(configured=True)), patch.object(
            agent, "stand", AsyncMock(return_value=bill_profile)
        ), patch.object(agent, "llm", AsyncMock(return_value=wording)) as llm:
            stream = events(await self.post(question))
        llm.assert_awaited_once()
        prompt = json.dumps(llm.await_args.args[0], ensure_ascii=False)
        for value in ("{DATE}", "Гороскоп дня", "15,00", "2026-12-04"):
            self.assertNotIn(value, prompt)
        self.assertEqual(stream[-2]["text"],
                         "По детализации несколько раз сняли по 15,00 ₽ за одну и ту же операцию «Гороскоп дня».")
        self.assertEqual(stream[-1], agent.Billing(bill_profile).charges(question))

    async def test_charge_dispute_preserves_operator_route(self):
        with patch.dict(os.environ, {"ENGINE_URL": "http://engine"}), patch.object(
            agent, "model", SimpleNamespace(configured=True)
        ), patch.object(
            routing, "classify", AsyncMock(return_value=Classification(4, "handoff", 0.9))
        ) as dot, patch.object(agent, "stand", new_callable=AsyncMock) as stand, patch.object(
            agent, "llm", new_callable=AsyncMock
        ) as llm:
            result = events(await self.post("Почему списали деньги? Я хочу оспорить списание."))[-1]
        dot.assert_not_awaited()
        stand.assert_not_awaited()
        llm.assert_not_awaited()
        self.assertEqual(result["type"], "handoff")

    async def test_vague_money_questions_offer_targeted_clarification(self):
        for question in ("Куда делись деньги?", "Деньги ушли, а пакет не появился"):
            with self.subTest(question=question), patch.dict(os.environ, {"ENGINE_URL": "http://engine"}), patch.object(
                agent, "model", SimpleNamespace(configured=True)
            ), patch.object(
                routing, "classify", AsyncMock(return_value=Classification(4, "handoff", 0.43))
            ) as dot, patch.object(agent, "stand", new_callable=AsyncMock) as stand, patch.object(
                agent, "llm", new_callable=AsyncMock
            ) as llm:
                result = events(await self.post(question))[-1]
            dot.assert_not_awaited()
            stand.assert_not_awaited()
            llm.assert_not_awaited()
            self.assertIn("или проверить пополнение?", result["text"])
            self.assertEqual([button["label"] for button in result["buttons"]], ["Списания", "Пополнение"])

    async def test_money_clarification_buttons_read_the_corresponding_profile_records(self):
        bill_profile = profile()
        bill_profile["billing"]["payment"] = [{"sum": "100", "date": "2026-12-01", "type": "payment"}]
        bill_profile["detalization"] = {"operations": [{"name": "SMS", "price": "15"}]}
        buttons = events(await self.post("Куда делись деньги?"))[-1]["buttons"]
        with patch.dict(os.environ, {"ENGINE_URL": "http://engine"}), patch.object(
            agent, "stand", AsyncMock(return_value=bill_profile)
        ) as stand, patch.object(routing, "classify", new_callable=AsyncMock) as dot:
            charges, payments = [events(await self.post(button["text"]))[-1] for button in buttons]
        dot.assert_not_awaited()
        self.assertEqual(stand.await_count, 2)
        self.assertTrue(all(call.args == ("GET", "/profile", "Bearer subscriber-1")
                            for call in stand.await_args_list))
        self.assertEqual(charges["title"], "Операции из детализации")
        self.assertEqual(payments["title"], "Пополнения в профиле")
        self.assertEqual(payments["rows"], [{"label": "2026-12-01", "value": "100,00 ₽"}])

    async def test_uncertain_money_uses_model_topic_cue_without_sending_message_or_amount(self):
        question = "Списание 15 ₽ непонятное, что это было?"
        bill_profile = profile()
        bill_profile["detalization"] = {"operations": [
            {"name": "SMS", "price": "15"}, {"name": "Звонок", "price": "15"},
        ]}
        for answer, expected_type in [("charges", "card"), ("payment_status", "message")]:
            with self.subTest(answer=answer), patch.dict(os.environ, {"ENGINE_URL": "http://engine"}), patch.object(
                agent, "model", SimpleNamespace(configured=True)
            ), patch.object(
                routing, "classify", AsyncMock(return_value=Classification(4, "clarify", 0.43))
            ), patch.object(agent, "llm", AsyncMock(return_value=answer)) as llm, patch.object(
                agent, "stand", AsyncMock(return_value=bill_profile)
            ) as stand:
                result = events(await self.post(question))[-1]
            llm.assert_awaited_once()
            prompt = llm.await_args.args[0]
            self.assertNotIn(question, json.dumps(prompt, ensure_ascii=False))
            self.assertNotIn("15", json.dumps(prompt, ensure_ascii=False))
            self.assertEqual(result["type"], expected_type)
            self.assertEqual(stand.await_count, int(answer == "charges"))

    async def test_missing_payment_and_refund_remain_different_routes(self):
        with patch.dict(os.environ, {"ENGINE_URL": "http://engine"}), patch.object(
            agent, "stand", AsyncMock(return_value=profile())
        ) as stand, patch.object(routing, "classify", new_callable=AsyncMock) as dot:
            missing = events(await self.post("Пополнение не зачислилось"))[-1]
            refund = events(await self.post("Верните ошибочный платёж"))[-1]
        dot.assert_not_awaited()
        stand.assert_awaited_once_with("GET", "/profile", "Bearer subscriber-1")
        self.assertIn("нет записей о пополнениях", missing["text"])
        self.assertEqual(refund["type"], "handoff")

    async def test_roaming_followup_uses_history_and_country_specific_kb_excerpt(self):
        history = [
            {"role": "user", "content": "Как работает роуминг?"},
            {"role": "assistant", "content": "Для какой страны нужны условия связи?"},
        ]
        kb = {"results": [
            {"title": "Роуминг", "text": "В Грузии действуют отдельные условия."},
            {"title": "Роуминг", "text": "В Турции доступность интернета зависит от сети партнёра."},
        ]}
        with patch.dict(os.environ, {"ENGINE_URL": "http://engine"}), patch.object(
            agent, "stand", AsyncMock(return_value=kb)
        ) as stand, patch.object(routing, "classify", new_callable=AsyncMock) as dot, patch.object(
            agent, "llm", new_callable=AsyncMock
        ) as llm:
            result = events(await self.post("А в Турции?", history=history))[-1]
        stand.assert_awaited_once_with(
            "GET", "/kb/search", "Bearer subscriber-1", params={"q": "роуминг Турция", "limit": 5},
        )
        dot.assert_not_awaited()
        llm.assert_not_awaited()
        self.assertIn("роуминге в Турции", result["text"])
        self.assertIn("сети партнёра", result["text"])
        self.assertNotIn("Грузии", result["text"])

    async def test_roaming_followup_keeps_topic_when_kb_is_generic_or_unavailable(self):
        history = [{"role": "user", "content": "Что с роумингом за границей?"}]
        for response, wording in [
            ({"results": [{"title": "Роуминг", "text": "Стоимость зависит от тарифа."}]},
             "нет подтверждённых условий"),
            (httpx.ReadTimeout("stand timeout"), "не удалось проверить"),
        ]:
            with self.subTest(response=response), patch.object(
                agent, "stand", AsyncMock(side_effect=[response])
            ) as stand:
                result = events(await self.post("А в Турции?", history=history))[-1]
            stand.assert_awaited_once()
            self.assertIn("роуминге в Турции", result["text"])
            self.assertIn(wording, result["text"])

    async def test_roaming_without_country_asks_and_stale_history_does_not_route(self):
        history = [
            {"role": "user", "content": "Как работает роуминг?"},
            {"role": "user", "content": "Проверь баланс"},
        ]
        with patch.object(agent, "stand", new_callable=AsyncMock) as stand:
            direct = events(await self.post("Как работает роуминг?"))[-1]
            stale = events(await self.post("А в Турции?", history=history))[-1]
        stand.assert_not_awaited()
        self.assertIn("Для какой страны", direct["text"])
        self.assertEqual(stale["text"], "Что хотите проверить?")

    async def test_classification_paths_do_not_read_unneeded_profile(self):
        cases = [
            (Classification(0, "clarify", 0.0), "Что хотите проверить?"),
            (Classification(11, "self", 0.9), "Этот вопрос пока не могу обработать."),
            (Classification(4, "handoff", 0.9), None),
        ]
        for classification, text in cases:
            with self.subTest(classification=classification):
                with patch.dict(os.environ, {"ENGINE_URL": "http://engine"}), patch.object(
                    routing, "classify", return_value=classification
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
                routing, "classify", new_callable=AsyncMock
            ) as classifier, patch.object(agent, "stand", new_callable=AsyncMock) as stand:
                stand.return_value = profile()
                self.assertEqual(events(await self.post(phrase))[-1]["type"], result_type)
                classifier.assert_not_awaited()
                stand.assert_awaited_once_with("GET", "/profile", "Bearer subscriber-1")

    async def test_number_guard_runs_before_external_calls(self):
        with patch.dict(os.environ, {"ENGINE_URL": "http://engine"}), patch.object(
            routing, "classify", new_callable=AsyncMock
        ) as classifier, patch.object(agent, "stand", new_callable=AsyncMock) as stand:
            result = events(await self.post("Баланс другого номера +7 (900) 000-00-11"))[-1]
            classifier.assert_not_awaited()
            stand.assert_not_awaited()
        self.assertIn("показать данные только номера", result["text"])


if __name__ == "__main__":
    unittest.main()
