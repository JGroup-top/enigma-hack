"""Disambiguate questions about charges and payments using local topic cues."""
import asyncio
from collections.abc import Awaitable, Callable
import re
from typing import Literal


MoneyRoute = Literal["charges", "payment_status", "money_clarify"]
CHARGE_HINT = re.compile(r"\b(?:списа\w*|снял\w*|удерж\w*|детализац\w*)\b", re.IGNORECASE)
PAYMENT_HINT = re.compile(r"\b(?:плат[её]ж\w*|пополн\w*|оплат\w*)\b", re.IGNORECASE)
UNCLEAR_MONEY = re.compile(
    r"\bкуда\b[^.!?]{0,40}\bденьг\w*\b"
    r"|\bденьг\w*\s+(?:ушли|пропали|делись|исчезли)\b",
    re.IGNORECASE,
)
PAYMENT_CHECK = re.compile(
    r"(?:проверь(?:те)? (?:мо[её] |последнее )?пополнение|проверить пополнение)[.!?]*",
    re.IGNORECASE,
)
MISSING_PAYMENT = re.compile(
    r"\b(?:плат[её]ж\w*|пополнени\w*)\b[^.!?]{0,35}"
    r"\bне\s+(?:был\s+)?(?:зачисл\w*|дош\w*|поступ\w*|отобраз\w*|приш\w*)\b",
    re.IGNORECASE,
)
DISPUTE = re.compile(r"\b(?:оспор\w*|верн\w*|возврат\w*|ошибоч\w*|не соглас\w*)\b", re.IGNORECASE)


def explicit_money_route(message: str, local_intent: str) -> MoneyRoute | None:
    if local_intent not in {"clarify", "charges", "topup"} or DISPUTE.search(message):
        return None
    charge = bool(CHARGE_HINT.search(message))
    payment = bool(PAYMENT_HINT.search(message))
    if (charge == payment and UNCLEAR_MONEY.search(message)) or (charge and payment):
        return "money_clarify"
    if PAYMENT_CHECK.fullmatch(message.strip()) or MISSING_PAYMENT.search(message):
        return "payment_status"
    return None


async def resolve_uncertain_money(
    message: str, local_intent: str, call_model: Callable[[list[dict]], Awaitable[str]] | None,
) -> MoneyRoute | None:
    if local_intent not in {"clarify", "charges", "topup"} or DISPUTE.search(message):
        return None
    charge = bool(CHARGE_HINT.search(message))
    payment = bool(PAYMENT_HINT.search(message))
    if not (charge or payment or UNCLEAR_MONEY.search(message)):
        return None
    if charge == payment or call_model is None:
        return "money_clarify"

    # Send topic cues only. The subscriber's text and any amounts or dates stay in the agent.
    cue = "В запросе есть признак вопроса о списании." if charge else "В запросе есть признак вопроса о платеже."
    expected = "charges" if charge else "payment_status"
    prompt = [
        {"role": "system", "content": (
            "Выбери маршрут по признаку запроса абонента Мотива. "
            "Верни ровно одно слово: charges для детализации списаний, "
            "payment_status для истории пополнений, clarify если нужно уточнение."
        )},
        {"role": "user", "content": cue},
    ]
    try:
        answer = await asyncio.wait_for(call_model(prompt), timeout=3)
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError, ImportError):
        return "money_clarify"
    return expected if isinstance(answer, str) and answer.strip().lower() == expected else "money_clarify"


def money_clarification() -> dict:
    return {
        "type": "message",
        "text": "Вы хотите узнать, за что списали деньги, или проверить пополнение?",
        "buttons": [
            {"kind": "reply", "label": "Списания", "text": "Покажите детализацию списаний"},
            {"kind": "reply", "label": "Пополнение", "text": "Проверьте пополнение"},
        ],
    }
