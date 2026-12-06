from unittest.mock import AsyncMock, patch

import httpx
import json
import os
import unittest

import main as agent
from test_billing_rules import profile
from test_chat_contract import events


def as_history(question, assistant):
    return [{"role": "user", "content": question},
            {"role": "assistant", "content": assistant}]


class ContextRouteTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        env = patch.dict(os.environ, {"ENGINE_URL": "http://engine"})
        env.start()
        self.addCleanup(env.stop)
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=agent.app), base_url="http://agent")
        self.addAsyncCleanup(self.client.aclose)

    async def ask(self, query, history=()):
        response = await self.client.post("/chat", headers={"Authorization": "Bearer test"},
                                          json={"message": query, "history": list(history)})
        self.assertEqual(response.status_code, 200)
        return events(response)[-1]

    async def test_noisy_explicit_route_does_not_detour_to_classifier(self):
        p = profile(gb=0, unpaid=True, balances=("120",))
        with patch.object(agent, "stand", AsyncMock(return_value=p)) as stand, \
                patch.object(agent, "classify", AsyncMock()) as classify:
            replied = await self.ask("Привет, почиму не роботает интирнет???")
        self.assertIn("380,01 ₽", replied["text"])
        self.assertEqual(replied["buttons"][0]["amount"], 380.01)
        stand.assert_awaited_once_with("GET", "/profile", "Bearer test")
        classify.assert_not_awaited()

    async def test_date_then_edited_amount_and_standalone_clarification(self):
        with patch.object(agent, "stand", AsyncMock(return_value=profile())) as stand, \
                patch.dict(os.environ, {"ENGINE_URL": ""}):
            first = await self.ask("Когда спишут абонплату?")
            self.assertEqual(first["rows"][0]["label"], "Следующее списание")
            content = first["title"] + "\n" + "\n".join(f'{r["label"]}: {r["value"]}' for r in first["rows"])
            second = await self.ask("а скока?", as_history("Когда спишут абонплату?", content))
            self.assertEqual(second["rows"], [{"label": "Абонплата", "value": "500,00 ₽"}])
            alone = await self.ask("а скока?")
            self.assertIn("проверить", alone["text"])
        self.assertEqual(stand.await_count, 2)

    async def test_roaming_context_and_topic_boundary(self):
        kb = {"results": [{"title": "Роуминг", "text": "Роуминг в Турции доступен."}]}
        with patch.object(agent, "stand", AsyncMock(return_value=kb)) as stand:
            first = await self.ask("Скажи про роуменг")
            self.assertIn("какой страны", first["text"])
            second = await self.ask("А в Турцыи?", as_history("Скажи про роуменг", first["text"]))
            self.assertIn("В базе знаний", second["text"])
            off_topic = await self.ask("Посоветуй фильм на вечер")
            self.assertNotIn("buttons", off_topic)
            self.assertIn("Мотив", off_topic["text"])
        stand.assert_awaited_once_with("GET", "/kb/search", "Bearer test",
                                       params={"q": "роуминг Турция", "limit": 5})

    async def test_roaming_bare_destination_and_alias_without_hijacking_topic(self):
        generic = {"results": [{"title": "Международный роуминг", "text": "Роуминг в Грузии доступен."}]}
        with patch.object(agent, "stand", AsyncMock(return_value=generic)) as stand:
            first = await self.ask("Расскажи о роуминге")
            egypt = await self.ask("Египет", as_history("Расскажи о роуминге", first["text"]))
            self.assertIn("в Египте", egypt["text"])
            self.assertIn("https://rg.motivtelecom.ru/egypt", egypt["text"])
            self.assertNotIn("Грузии", egypt["text"])
            kaz = await self.ask("КЗ", as_history("Египет", egypt["text"]))
            self.assertIn("в Казахстане", kaz["text"])
            self.assertIn("motivtelecom.ru/sverdlovsk_oblast/", kaz["text"])
            self.assertEqual(stand.await_count, 4)
            standalone = await self.ask("Египет", as_history("Привет", "Здравствуйте. Чем помочь?"))
            self.assertNotIn("в Египте", standalone["text"])
            self.assertEqual(stand.await_count, 4)

    async def test_roaming_model_receives_dialogue_context_for_country_outside_local_list(self):
        first = "Вы спрашиваете о роуминге. Для какой страны нужны условия связи?"
        history = as_history("Какой роуминг?", first)
        kb = {"results": [{"title": "Роуминг", "text": "Роуминг в Норвегии доступен."}]}
        llm = AsyncMock(side_effect=['{"intent":"new_country","country":"Норвегия"}',
                                     '{"intent":"same_country"}'])
        with patch.object(agent, "gigachat", object()), patch.object(agent, "llm", llm), \
                patch.object(agent, "stand", AsyncMock(return_value=kb)) as stand, \
                patch.object(agent, "classify_social", AsyncMock()) as social:
            reply = await self.ask("А что насчёт Норвегии?", history)
            self.assertIn("Роуминг в Норвегии доступен", reply["text"])
            again = await self.ask("а почём звонки?", as_history("А что насчёт Норвегии?", reply["text"]))
            self.assertIn("Роуминг в Норвегии доступен", again["text"])
        first_context = json.loads(llm.await_args_list[0].args[0][1]["content"])
        self.assertTrue(first_context["asked_for_country"])
        self.assertTrue(first_context["roaming_context"])
        self.assertEqual(json.loads(llm.await_args_list[1].args[0][1]["content"])["previous_country"], "Норвегия")
        self.assertEqual([x.args[1] for x in stand.await_args_list], ["/kb/search", "/kb/search"])
        social.assert_not_awaited()

    async def test_roaming_model_cannot_invent_country_or_intercept_explicit_billing(self):
        first = "Вы спрашиваете о роуминге. Для какой страны нужны условия связи?"
        history = as_history("Какой роуминг?", first)
        model = AsyncMock(return_value='{"intent":"new_country","country":"Норвегия","price":1}')
        with patch.object(agent, "gigachat", object()), patch.object(agent, "llm", model), \
                patch.object(agent, "stand", AsyncMock(return_value=profile())) as stand:
            rejected = await self.ask("а что там?", history)
            self.assertEqual(rejected["text"], first)
            stand.assert_not_awaited()
            billing = await self.ask("Какой у меня баланс?", history)
            self.assertEqual(billing["rows"][0]["label"], "Баланс")
        model.assert_awaited_once()
        stand.assert_awaited_once_with("GET", "/profile", "Bearer test")

    async def test_roaming_published_rates_are_dated_and_used_without_stand_matches(self):
        from datetime import date
        from ai_support.roaming import published_price

        with patch("ai_support.roaming.published_price",
                   side_effect=lambda country: published_price(country, date(2026, 12, 6))), \
                patch.object(agent, "stand", AsyncMock(return_value={"results": []})):
            for country, network, rate in (
                ("Казахстан", "KaR-TeL LLP", "40"),
                ("Турция", "TT Mobil", "30"),
                ("Армения", "VEON", "50"),
                ("Египет", "Orange Egypt", "50"),
            ):
                answer = await self.ask("Роуминг: " + country)
                self.assertIn(network, answer["text"])
                self.assertIn(f"{rate} ₽/мин", answer["text"])
                self.assertIn("проверено 06.12.2026", answer["text"])
        self.assertIsNone(published_price("Казахстан", date(2026, 12, 14)))
        self.assertIsNone(published_price("Норвегия", date(2026, 12, 6)))

    async def test_roaming_country_only_query_and_scoped_evidence(self):
        generic = {"results": [{"title": "Роуминг", "text": "Роуминг в Турции доступен."}]}
        specific = {"results": [{"title": "Международный роуминг", "section": "Армения",
                                 "text": "Условия для выбранной страны."}]}
        with patch.object(agent, "stand", AsyncMock(side_effect=[generic, specific])) as stand:
            answer = await self.ask("Роуминг в Армении")
        self.assertIn("В базе знаний", answer["text"])
        self.assertIn("Армения: Условия для выбранной страны.", answer["text"])
        self.assertNotIn("Турции", answer["text"])
        self.assertEqual([x.kwargs["params"]["q"] for x in stand.await_args_list],
                         ["роуминг Армения", "Армения"])

    async def test_roaming_armenia_notice_is_not_a_tariff(self):
        article = {"results": [{"article_id": 944, "title": "Международный роуминг",
                                "section": "ENIGMA HACK — публичные статьи",
                                "text": "- Грузия — другой оператор.\n"
                                        "- Армения — в сети VEON могут не приходить SMS. "
                                        "Зарегистрируйтесь в другой доступной сети.\n"
                                        "- Турция — другая сеть."}]}
        with patch.object(agent, "stand", AsyncMock(return_value=article)):
            answer = await self.ask("А Армения?", as_history("Какой роуминг?", "Вы спрашиваете о роуминге. Для какой страны нужны условия связи?"))
        self.assertIn("VEON могут не приходить SMS", answer["text"])
        self.assertIn("Зарегистрируйтесь в другой доступной сети", answer["text"])
        self.assertIn("официальной странице роуминга Мотива", answer["text"])
        self.assertNotIn("другой оператор", answer["text"])
        self.assertNotIn("другая сеть", answer["text"])

    async def test_arbitrary_topup_for_positive_balance_and_split_request(self):
        acct = profile(balances=("550",))
        with patch.object(agent, "stand", AsyncMock(return_value=acct)) as stand:
            for phrase, amount in (("Хочу пополнить баланс нп 150 рублей", 150),
                                   ("Пополнить на 150,35 ₽", 150.35),
                                   ("Пополнить на 1 рубль", 1),
                                   ("Пополнить на 15 000 ₽", 15000),
                                   ("Пополнить на 15к", 15000)):
                result = await self.ask(phrase)
                self.assertEqual((result["buttons"][0]["kind"], result["buttons"][0]["amount"]), ("topup", amount))
            first = await self.ask("Пополнить баланс")
            self.assertEqual(first["buttons"], [{"kind": "topup", "label": "Ввести сумму"}])
            result = await self.ask("150", as_history("Пополнить баланс", first["text"]))
            self.assertEqual(result["buttons"][0]["amount"], 150)
            self.assertTrue(all(call.args == ("GET", "/profile", "Bearer test") for call in stand.await_args_list))

    async def test_topup_respects_limit_and_rejects_bad_amount_without_writes(self):
        acct = profile(balances=("550",))
        acct["payment_limit"]["left_rub"] = 150
        with patch.object(agent, "stand", AsyncMock(return_value=acct)):
            for phrase in ("Пополнить баланс на 151", "Пополнить на 15001", "Пополнить на 0,99",
                           "Пополнить на -150", "Пополнить на 150,001", "Пополнить на 100 или 150"):
                answer = await self.ask(phrase)
                self.assertFalse(any(b.get("kind") == "topup" for b in answer.get("buttons", [])), phrase)
            status = await self.ask("Когда прошло пополнение 150 рублей?")
            self.assertFalse(any(b.get("kind") == "topup" for b in status.get("buttons", [])))

    async def test_payment_status_only_checks_ledger_and_keeps_number_guard(self):
        p = profile()
        p["billing"]["payment"] = [{"sum": "13.50", "date": "06.12.2026"}]
        with patch.object(agent, "stand", AsyncMock(return_value=p)) as stand, \
                patch.object(agent, "classify", AsyncMock()) as classify:
            blocked = await self.ask("Оплата прошла на 9000000011?")
            queried = await self.ask("Оно оплатилост?")
        self.assertIn("только номера", blocked["text"])
        self.assertIn("13,50 ₽", queried["text"])
        self.assertIn("запись из истории", queried["text"])
        self.assertNotIn("buttons", queried)
        stand.assert_awaited_once_with("GET", "/profile", "Bearer test")
        classify.assert_not_awaited()

    async def test_payment_history_empty_is_not_a_rejection(self):
        with patch.object(agent, "stand", AsyncMock(return_value=profile())):
            answer = await self.ask("Прошла ли оплата?")
        self.assertIn("не означает", answer["text"])
        self.assertNotIn("buttons", answer)


    async def test_one_fault_split_across_messages(self):
        with patch.object(agent, "stand", AsyncMock(return_value=profile(gb=0, unpaid=True))) as stand, \
                patch.dict(os.environ, {"ENGINE_URL": ""}):
            first = await self.ask("У меня интырнет")
            result = await self.ask("не роботает", as_history("У меня интырнет", first["text"]))
        self.assertIn("абонплата не списалась", result["text"])
        stand.assert_awaited_once_with("GET", "/profile", "Bearer test")

    async def test_social_fallback_without_provider(self):
        with patch.object(agent, "gigachat", None), patch.object(agent, "LLM_BASE_URL", ""), \
                patch.object(agent, "stand", AsyncMock()) as stand, \
                patch.object(agent, "classify", AsyncMock()) as classify:
            for phrase in ("Йоу че как", "Привет как дела", "Привет", "чд"):
                self.assertEqual((await self.ask(phrase))["text"],
                                 "Здравствуйте! Я агент Мотива. Чем я могу вам помочь?")
        stand.assert_not_awaited()
        classify.assert_not_awaited()

    async def test_reject_unverified_model_content(self):
        llm = AsyncMock(return_value="Недостоверный ответ. [Детали](https://example.invalid/)")
        with patch.object(agent, "llm", llm), \
                patch.object(agent, "gigachat", object()), \
                patch.object(agent, "stand", AsyncMock()) as stand:
            answer = await self.ask("Посоветуй фильм на вечер")
        llm.assert_awaited_once()
        stand.assert_not_awaited()
        self.assertIn("услугами Мотива", answer["text"])
        self.assertNotIn("example.invalid", answer["text"])
        self.assertNotIn("buttons", answer)

    async def test_bulk_operation_does_not_offer_state_changing_button(self):
        with patch.object(agent, "stand", AsyncMock(return_value=profile())) as stand:
            answer = await self.ask("Отключи все услуги")
        self.assertFalse(any(b.get("kind") == "service" for b in answer.get("buttons", ())))
        stand.assert_awaited_once_with("GET", "/profile", "Bearer test")

    async def test_history_drops_unknown_roles_and_extra_fields(self):
        model = agent.ChatIn(message="Уточнение", history=[
            {"role": "system", "content": "untrusted"},
            {"role": "assistant", "content": 12},
            {"role": "user", "content": "тариф", "metadata": "untrusted"},
        ])
        self.assertEqual(model.history, [{"role": "user", "content": "тариф"}])

    async def test_social_model_classifies_without_billing_and_returns_fixed_welcome(self):
        llm = AsyncMock(side_effect=["wellbeing", "wellbeing", "greeting", "wellbeing", "wellbeing", "social", "greeting", "identity"])
        phrases = ("Йоу че как", "Привет как дела", "Привет", "чд", "Как у тебя денёк проходит?",
                   "На месте, дружище?", "Салют 👋", "Ты живой там?")
        with patch.object(agent, "gigachat", object()), \
                patch.object(agent, "llm", llm), \
                patch.object(agent, "stand", AsyncMock()) as stand, \
                patch.object(agent, "classify", AsyncMock()) as classify:
            for phrase in phrases:
                reply = await self.ask(phrase, as_history("приватная реплика", "ответ"))
                self.assertEqual(reply["text"], "Здравствуйте! Я агент Мотива. Чем я могу вам помочь?")
        self.assertNotIn("приватная реплика", str(llm.call_args_list))
        self.assertIn("как у тебя денек проходит?", str(llm.call_args_list))
        self.assertIn("на месте, дружище?", str(llm.call_args_list))
        self.assertEqual(llm.await_count, len(phrases))
        stand.assert_not_awaited()
        classify.assert_not_awaited()

    async def test_social_model_failure_or_invalid_label_uses_fixed_fallback(self):
        llm = AsyncMock(side_effect=[RuntimeError("test failure"), "А у вас как дела?", "support"])
        with patch.object(agent, "gigachat", object()), patch.object(agent, "llm", llm):
            for _ in range(3):
                reply = await self.ask("Как дела?")
                self.assertEqual(reply["text"], "Здравствуйте! Я агент Мотива. Чем я могу вам помочь?")

    async def test_greeting_with_billing_question_does_not_use_social_model(self):
        with patch.object(agent, "gigachat", object()), \
                patch.object(agent, "llm", AsyncMock()) as llm, \
                patch.object(agent, "stand", AsyncMock(return_value=profile())) as stand:
            answer = await self.ask("Привет, какой у меня баланс?")
        self.assertIn("Баланс", [r["label"] for r in answer["rows"]])
        stand.assert_awaited_once_with("GET", "/profile", "Bearer test")
        llm.assert_not_awaited()

    async def test_unresolved_request_to_help_keeps_standard_clarification(self):
        llm = AsyncMock(return_value="support")
        with patch.object(agent, "gigachat", object()), patch.object(agent, "llm", llm), \
                patch.dict(os.environ, {"ENGINE_URL": ""}):
            reply = await self.ask("Помогите, пожалуйста")
        self.assertIn("Что хотите проверить?", reply["text"])
        self.assertEqual(len(reply["buttons"]), 3)

    async def test_noise_never_enters_billing_classifier_or_handoff(self):
        llm = AsyncMock(side_effect=["clarify", "support", RuntimeError("model unavailable"), "social"])
        with patch.object(agent, "gigachat", object()), \
                patch.object(agent, "llm", llm), \
                patch.object(agent, "classify", AsyncMock()) as classify, \
                patch.object(agent, "stand", AsyncMock()) as stand:
            for phrase in ("52", "42", "???", "абоба", "пум пам", "фывапр", "бубуз"):
                reply = await self.ask(phrase)
                self.assertIn("Что хотите проверить?", reply["text"])
                self.assertTrue(all(b["kind"] == "reply" for b in reply["buttons"]))
        self.assertEqual(llm.await_count, 4)
        classify.assert_not_awaited()
        stand.assert_not_awaited()

    async def test_farewell_uses_language_model_type_and_fixed_reply(self):
        llm = AsyncMock(return_value="farewell")
        with patch.object(agent, "gigachat", object()), \
                patch.object(agent, "llm", llm), \
                patch.object(agent, "classify", AsyncMock()) as classify:
            reply = await self.ask("Ну ладно, бывайте")
        self.assertTrue(reply["text"].startswith("До свидания!"))
        llm.assert_awaited_once()
        classify.assert_not_awaited()

    async def test_screenshot_feedback_is_acknowledged_without_escalation(self):
        llm = AsyncMock(return_value="clarify")
        with patch.object(agent, "gigachat", object()), patch.object(agent, "llm", llm), \
                patch.object(agent, "classify", AsyncMock()) as classify, \
                patch.object(agent, "stand", AsyncMock()) as stand:
            answer = await self.ask("ты чмо")
        self.assertIn("Расскажите, что не получилось", answer["text"])
        self.assertNotIn("buttons", answer)
        llm.assert_awaited_once()
        classify.assert_not_awaited()
        stand.assert_not_awaited()

    async def test_screenshot_tariff_typos_offer_help_not_automatic_handoff(self):
        with patch.object(agent, "stand", AsyncMock()) as stand, \
                patch.object(agent, "classify", AsyncMock()) as classify:
            for phrase in ("Хочу поменчть таиф", "Смени мне тариф", "Хочу перейти на другой тариф"):
                answer = await self.ask(phrase)
                self.assertIn("Хотите сменить тариф", answer["text"])
                self.assertEqual(answer["type"], "message")
                self.assertEqual(answer["buttons"][0]["kind"], "reply")
                self.assertEqual(answer["buttons"][1]["intent"], "tariff_change")
        stand.assert_not_awaited()
        classify.assert_not_awaited()

    async def test_uncertain_classifier_gives_model_read_only_control(self):
        from classifier import Classification
        llm = AsyncMock(return_value="balance")
        with patch.object(agent, "gigachat", object()), patch.object(agent, "llm", llm), \
                patch.object(agent, "classify", AsyncMock(return_value=Classification(15, "handoff", 0.30))) as classifier, \
                patch.object(agent, "stand", AsyncMock(return_value=profile(balances=("127",)))) as stand:
            event = await self.ask("На счету вообще что-нибудь есть?")
        self.assertEqual(event["rows"], [{"label": "Баланс", "value": "127,00 ₽"}])
        classifier.assert_awaited_once()
        llm.assert_awaited_once()
        stand.assert_awaited_once_with("GET", "/profile", "Bearer test")

    async def test_uncertain_model_cannot_choose_arbitrary_action(self):
        from classifier import FALLBACK
        with patch.object(agent, "gigachat", object()), \
                patch.object(agent, "llm", AsyncMock(return_value="reset")) as llm, \
                patch.object(agent, "classify", AsyncMock(return_value=FALLBACK)), \
                patch.object(agent, "stand", AsyncMock()) as stand:
            event = await self.ask("Что у меня там по счету?")
        self.assertIn("Что хотите проверить?", event["text"])
        self.assertTrue(all(b["kind"] == "reply" for b in event["buttons"]))
        llm.assert_awaited_once()
        stand.assert_not_awaited()

    async def test_ai_fallback_offers_tariff_choice_without_mutation(self):
        from classifier import FALLBACK
        with patch.object(agent, "gigachat", object()), \
                patch.object(agent, "llm", AsyncMock(return_value="tariff_change")) as llm, \
                patch.object(agent, "classify", AsyncMock(return_value=FALLBACK)), \
                patch.object(agent, "stand", AsyncMock()) as stand:
            reply = await self.ask("Хочу, чтобы связь обходилась дешевле")
        self.assertIn("Хотите сменить тариф", reply["text"])
        self.assertEqual(reply["type"], "message")
        self.assertEqual(reply["buttons"][1]["kind"], "handoff")
        llm.assert_awaited_once()
        stand.assert_not_awaited()

    def test_past_and_negated_tariff_messages_are_not_change_requests(self):
        from context_routes import is_tariff_change, normalize
        for phrase in ("Не хочу менять тариф", "Не надо поменять тариф", "Почему поменяли тариф?"):
            self.assertFalse(is_tariff_change(normalize(phrase)), phrase)

    @staticmethod
    def melody_profile(active=False):
        snapshot = profile()
        snapshot["available_services"].append({
            "id": 2101, "name": "Мелодия вместо гудка", "price_rub": 3,
            "period": "в сутки", "conditions": "Мелодия для звонящих вместо гудка.",
            "is_active": active, "can_activate": not active, "can_deactivate": active,
        })
        return snapshot

    async def test_melody_request_from_screenshot_reads_actual_service_offer(self):
        with patch.object(agent, "stand", AsyncMock(return_value=self.melody_profile())) as stand, \
                patch.object(agent, "classify", AsyncMock()) as classifier:
            for phrase in ("Давай подклюсим мелодию вместо гудка", "Давай подключим мелодию вместо гудка"):
                reply = await self.ask(phrase, as_history("Какие услуги есть?", "Доступные услуги\nМелодия вместо гудка"))
                self.assertIn("3,00 ₽ (в сутки)", reply["text"])
                self.assertIn("Мелодия для звонящих", reply["text"])
                self.assertIn("код", reply["text"])
                self.assertEqual(len(reply["buttons"]), 1)
                self.assertEqual((reply["buttons"][0]["service_id"], reply["buttons"][0]["action"]), (2101, "activate"))
        self.assertEqual([x.args for x in stand.await_args_list],
                         [("GET", "/profile", "Bearer test")] * 2)
        classifier.assert_not_awaited()

    async def test_existing_melody_is_not_offered_for_activation_again(self):
        with patch.object(agent, "stand", AsyncMock(return_value=self.melody_profile(active=True))):
            answer = await self.ask("Подключи мелодию вместо гудка")
        self.assertIn("уже подключена", answer["text"])
        self.assertNotIn("buttons", answer)

    async def test_mixed_service_actions_never_get_a_service_button(self):
        with patch.object(agent, "stand", AsyncMock(return_value=self.melody_profile())) as stand:
            answer = await self.ask("Подключи мелодию вместо гудка и отключи Гороскоп дня")
        self.assertIn("Возможно, вы имели в виду", answer["text"])
        self.assertTrue(all(x["kind"] == "reply" and x["label"] == x["text"] for x in answer["buttons"]))
        stand.assert_awaited_once_with("GET", "/profile", "Bearer test")

    async def test_unseen_typos_in_action_and_service_name(self):
        with patch.object(agent, "stand", AsyncMock(return_value=self.melody_profile())) as stand:
            answer = await self.ask("Давайте подклчюим млеодию вмесот гудка, пожалуйста")
        self.assertIn("3,00 ₽", answer["text"])
        self.assertEqual(answer["buttons"][0]["service_id"], 2101)
        self.assertEqual(answer["buttons"][0]["action"], "activate")
        stand.assert_awaited_once_with("GET", "/profile", "Bearer test")

    async def test_low_confidence_service_asks_for_exact_reply_message(self):
        with patch.object(agent, "stand", AsyncMock(return_value=self.melody_profile())):
            answer = await self.ask("Подключи милодея вместо гудка")
            self.assertIn("Возможно, вы имели в виду", answer["text"])
            choice = answer["buttons"][0]
            self.assertEqual(choice, {"kind": "reply", "label": "Подключить «Мелодия вместо гудка»",
                                      "text": "Подключить «Мелодия вместо гудка»"})
            chosen = await self.ask(choice["text"])
        self.assertEqual(chosen["buttons"][0]["service_id"], 2101)
        self.assertEqual(chosen["buttons"][0]["kind"], "service")

    async def test_fuzzy_packages_never_change_number(self):
        with patch.object(agent, "stand", AsyncMock(return_value=profile())):
            wrong = await self.ask("Подключи 30гб")
            right = await self.ask("Подключи 3гб")
        self.assertTrue(all(b["kind"] == "reply" for b in wrong["buttons"]))
        self.assertEqual(right["buttons"][0]["service_id"], 1740)

    def test_sliding_window_is_relative_and_does_not_cross_sentences(self):
        from ai_support.fuzzy import token_cost, window_cost
        self.assertEqual(window_cost("давай млеодию вмесот гудка пожалуйста", "мелодию вместо гудка"), 2)
        self.assertIsNone(window_cost("мелодию. вместо гудка", "мелодию вместо гудка"))
        self.assertIsNone(window_cost("30 ГБ", "3 ГБ"))
        self.assertIsNone(token_cost("да", "не"))

    async def test_unlisted_catalogue_name_is_matched_from_profile(self):
        snapshot = profile()
        snapshot["available_services"].append({
            "id": 113, "name": "Музыкальный архив", "price_rub": 4,
            "period": "в сутки", "conditions": "Условия из профиля",
            "is_active": False, "can_activate": True, "can_deactivate": False,
        })
        with patch.object(agent, "stand", AsyncMock(return_value=snapshot)):
            event = await self.ask("Подключи музыкальныи архви")
        self.assertIn("Музыкальный архив", event["text"])
        self.assertIn("4,00 ₽", event["text"])
        self.assertEqual(event["buttons"][0]["service_id"], 113)

    async def test_unlimited_examples_have_relevant_choices_not_generic_buttons(self):
        with patch.object(agent, "stand", AsyncMock(return_value=profile())) as stand, \
                patch.object(agent, "classify", AsyncMock()) as classifier:
            simple = await self.ask("хочу безлемит")
            data = await self.ask("Хочу интернет безлметиный")
            package = await self.ask(data["buttons"][0]["text"])
        self.assertIn("или безлимитные звонки", simple["text"])
        self.assertEqual([x["text"] for x in simple["buttons"]],
                         ["Хочу безлимитный интернет", "Хочу безлимитные звонки"])
        self.assertIn("не вижу безлимитного интернета", data["text"])
        self.assertEqual(data["buttons"][0]["text"], "Какие интернет-пакеты доступны?")
        self.assertEqual(package["title"], "Доступные интернет-пакеты")
        self.assertEqual(package["buttons"][0]["service_id"], 1740)
        self.assertEqual([x.args for x in stand.await_args_list],
                         [("GET", "/profile", "Bearer test")] * 2)
        classifier.assert_not_awaited()

    async def test_unlimited_is_offered_only_when_confirmed_in_profile(self):
        data = profile()
        data["available_services"].append({
            "id": 113, "name": "Безлимитный интернет", "price_rub": 19,
            "can_activate": True, "is_active": False, "conditions": "Условия стенда.",
        })
        with patch.object(agent, "stand", AsyncMock(return_value=data)):
            result = await self.ask("Хочу безлимитный интернет")
            data["available_services"][-1]["name"] = "Безлимитный интернет только в соцсетях"
            limited = await self.ask("Хочу безлимитный интернет")
        self.assertIn("19,00 ₽", result["text"])
        self.assertIn("подтверждается кодом из SMS", result["text"])
        self.assertEqual(result["buttons"][0]["service_id"], 113)
        self.assertTrue(all(b["kind"] == "reply" for b in limited["buttons"]))

    async def test_unlimited_request_does_not_override_outage_or_pack_balance(self):
        with patch.object(agent, "stand", AsyncMock(return_value=profile(gb=0, unpaid=True))):
            outage = await self.ask("Почему не работает безлимитный интернет?")
            packs = await self.ask("Сколько минут осталось на безлимите?")
        self.assertIn("абонплата не списалась", outage["text"])
        self.assertEqual(packs["type"], "card")
