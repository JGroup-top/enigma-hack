from unittest.mock import AsyncMock, patch

import httpx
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

    async def test_social_replies_do_not_call_model_or_billing(self):
        with patch.object(agent, "stand", AsyncMock()) as stand, \
                patch.object(agent, "classify", AsyncMock()) as classify, \
                patch.object(agent, "llm", AsyncMock()) as llm:
            hi = await self.ask("Привет!")
            how = await self.ask("Привет, как у вас дела?")
            who = await self.ask("Кто ты?")
        self.assertIn("Чем могу помочь?", hi["text"])
        self.assertIn("Чем могу помочь с услугами Мотива?", how["text"])
        self.assertNotIn("у вас как дела", how["text"].lower())
        self.assertIn("агент поддержки Мотива", who["text"])
        stand.assert_not_awaited()
        classify.assert_not_awaited()
        llm.assert_not_awaited()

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
