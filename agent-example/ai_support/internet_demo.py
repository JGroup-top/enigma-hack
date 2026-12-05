"""Explicit demo fixture; never use its fixed amount as live subscriber data."""
from collections.abc import Awaitable, Callable
from decimal import Decimal

from .internet_explanation import explain_unpaid


MINIMUM_TOPUP = Decimal("193.01")
FALLBACK_EXPLANATION = "Абонплата не списалась, а пакет интернета закончился."
NEXT_STEP = "После пополнения включите и выключите авиарежим."


async def internet_demo_events(explain: Callable[[list[dict]], Awaitable[str]] | None = None):
    yield {"type": "status", "label": "Проверяю демонстрационный сценарий…"}
    explanation = FALLBACK_EXPLANATION
    if explain is not None:
        yield {"type": "status", "label": "Формулирую ответ…"}
        explanation = await explain_unpaid(explain) or explanation
    amount = f"{MINIMUM_TOPUP:.2f}".replace(".", ",") + " ₽"
    yield {"type": "message", "text": f"Демонстрационный пример: {explanation} {NEXT_STEP}"}
    yield {"type": "card", "title": "Пример пополнения (не данные абонента)",
           "rows": [{"label": "Пример суммы", "value": amount}], "buttons": []}
