"""Regression tests for routing ordinary billing questions."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import main as agent
import routing
from billing_rules import route
from test_billing_rules import profile

QUESTION = "А сколько это будет стоить?"
HISTORY = [
    {"role": "user", "content": "Когда следующее списание?"},
    {"role": "assistant", "content": "Данные по номеру\nСледующее списание: 20.12.2026"},
]


class BillingRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        for patcher in (
            patch.dict(os.environ, {"ENGINE_URL": "http://engine", "ENGINE_THRESHOLD": "0"}),
            patch.object(agent, "model", SimpleNamespace(configured=True)),
            patch.object(agent, "llm", new_callable=AsyncMock),
            patch.object(routing, "classify", new_callable=AsyncMock),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    async def select(self, text, history=None):
        return await routing.select_route(text, history or [], route(text), call_model=agent.llm)

    async def test_plain_charge_question_is_not_escalated(self):
        self.assertEqual(await self.select("Почему списались деньги?"), ("charges", set()))
        routing.classify.assert_not_awaited()

    async def test_explicit_charge_dispute_still_goes_to_operator(self):
        self.assertEqual(await self.select("Хочу оспорить списание"), ("handoff", ()))
        routing.classify.assert_not_awaited()
        agent.llm.assert_not_awaited()

    async def test_followup_converts_valid_model_label_to_billing_amount(self):
        agent.llm.return_value = "tariff_price"
        with patch.object(agent, "stand", AsyncMock(return_value=profile())) as stand:
            message = agent.ChatIn(message=QUESTION, history=HISTORY)
            events = [event async for event in agent.handle(message, "Bearer subscriber")]
        self.assertEqual(events[-1]["type"], "card")
        self.assertIn({"label": "Абонплата", "value": "500,00 ₽"}, events[-1]["rows"])
        stand.assert_awaited_once_with("GET", "/profile", "Bearer subscriber")
        routing.classify.assert_not_awaited()
        agent.llm.assert_awaited_once()
        prompt = agent.llm.await_args.args[0]
        self.assertNotIn("20.12.2026", str(prompt))
        self.assertNotIn(HISTORY[0]["content"], str(prompt))
        self.assertEqual(prompt[-1]["content"], QUESTION)

    async def test_followup_uses_safe_billing_route_on_model_failure(self):
        agent.llm.side_effect = RuntimeError("offline")
        self.assertEqual(await self.select(QUESTION, HISTORY), ("facts", ("tariff",)))

    async def test_valid_clarification_from_model_does_not_read_profile(self):
        agent.llm.return_value = "clarify"
        self.assertEqual(await self.select(QUESTION, HISTORY), ("clarify", ()))

    async def test_standalone_price_question_does_not_become_roaming(self):
        self.assertEqual(await self.select(QUESTION), ("clarify", ()))
        routing.classify.assert_not_awaited()
        agent.llm.assert_not_awaited()

    async def test_new_roaming_topic_overrides_previous_card(self):
        self.assertEqual(await self.select("Сколько стоит роуминг в Турции?", HISTORY), ("roaming", ()))
        agent.llm.assert_not_awaited()
