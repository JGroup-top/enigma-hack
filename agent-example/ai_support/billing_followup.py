"""Resolve short billing follow-ups without sending history or billing data."""
import asyncio
from collections.abc import Awaitable, Callable
import logging
import re

from billing_rules import route

logger = logging.getLogger("uvicorn.error")
FOLLOWUP = re.compile(
    r"(?:а\s+)?(?:сколько\s+(?:(?:это|тогда)\s+)?"
    r"(?:будет стоить|стоит|спишут|спишется)|какая\s+сумма)[?!.]*",
    re.IGNORECASE,
)
DATE_CARD = re.compile(r"^Следующее списание:\s*\S", re.MULTILINE)


def follows_next_charge(history: list[dict]) -> bool:
    if len(history) < 2:
        return False
    question, answer = history[-2:]
    if question.get("role") != "user" or answer.get("role") != "assistant":
        return False
    text, card = question.get("content"), answer.get("content")
    if not isinstance(text, str) or not isinstance(card, str):
        return False
    intent, fields = route(text)
    return (
        intent == "facts" and "date" in fields
        and card.startswith("Данные по номеру\n") and DATE_CARD.search(card) is not None
    )


async def resolve_billing_followup(
    message: str, history: list[dict], call_model: Callable[[list[dict]], Awaitable[str]] | None,
) -> str | None:
    text = " ".join(message.strip().split())
    if not FOLLOWUP.fullmatch(text):
        return None
    if not follows_next_charge(history):
        return "clarify"
    # This narrow pattern admits no identifiers and no new topic. The previous
    # turn is reduced to a topic label; its date, text and profile stay local.
    if call_model is None:
        return "tariff_price"
    prompt = [
        {"role": "system", "content": (
            "Предыдущая тема: дата следующего списания абонплаты (next_charge). "
            "Определи, спрашивает ли абонент о сумме следующего списания. "
            "Верни только tariff_price или, если смысл неясен, clarify. "
            "Не отвечай на вопрос абонента и не называй суммы."
        )},
        {"role": "user", "content": text},
    ]
    try:
        answer = await asyncio.wait_for(call_model(prompt), timeout=3)
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError, ImportError) as error:
        logger.info("Billing follow-up: fallback after model error (%s)", type(error).__name__)
        return "tariff_price"
    label = answer.strip().lower() if isinstance(answer, str) else ""
    if label in {"tariff_price", "clarify"}:
        logger.info("Billing follow-up: accepted model label %s", label)
        return label
    return "tariff_price"
