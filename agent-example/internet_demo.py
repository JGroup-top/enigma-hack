"""Explicit demo fixture; never use its fixed amount as live subscriber data."""
import asyncio
from collections.abc import Awaitable, Callable
from decimal import Decimal
import logging
import re

MINIMUM_TOPUP = Decimal("193.01")
logger = logging.getLogger("uvicorn.error")
FALLBACK_EXPLANATION = "Абонплата не списалась, а пакет интернета закончился."
NEXT_STEP = "После пополнения включите и выключите авиарежим."
PACKAGE_CLAUSE = (r"(?:ваш )?(?:пакет (?:мобильного )?интернета|интернет-пакет"
                  r"|(?:(?:доступный|мобильный) )?(?:интернет-)?трафик) "
                  r"(?:закончился|исчерпан|израсходован)")
FEE_CLAUSE = (r"(?:абонплата|абонентская плата|плата за тариф) "
              r"(?:(?:ещ[её]|пока) )?не (?:списалась|(?:была )?списана)")
CLAUSE_SEPARATOR = r"(?:\. +|,? +(?:а|и) +)"
VERIFIED_EXPLANATION = re.compile(
    rf"(?:интернет (?:не работает|перестал работать), потому что )?"
    rf"(?:{PACKAGE_CLAUSE}{CLAUSE_SEPARATOR}{FEE_CLAUSE}"
    rf"|{FEE_CLAUSE}{CLAUSE_SEPARATOR}{PACKAGE_CLAUSE})\.?", re.IGNORECASE,
)


async def internet_demo_events(explain: Callable[[list[dict]], Awaitable[str]] | None = None):
    yield {"type": "status", "label": "Проверяю демонстрационный сценарий…"}
    explanation = FALLBACK_EXPLANATION
    if explain is not None:
        yield {"type": "status", "label": "Формулирую ответ…"}
        try:
            answer = await asyncio.wait_for(explain([
                {"role": "system", "content": "Ты редактор коротких сообщений. Перефразируй факты без выводов и пояснений."},
                {"role": "user", "content": (
                    "Факты: «Пакет интернета исчерпан. Абонентская плата не списалась». "
                    "Перефразируй их для абонента. Напиши не больше десяти слов. "
                    "Назови «пакет интернета» или «трафик» и скажи «закончился» или «исчерпан». "
                    "Затем скажи, что «абонплата не списалась» или «абонентская плата не списалась». "
                    "Верни только эти два утверждения. Пример: Трафик закончился. Абонплата не списалась."
                )},
            ]), timeout=5)
        except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError, TimeoutError) as error:
            logger.info("Internet demo: fallback after model error (%s)", type(error).__name__)
        else:
            if isinstance(answer, str) and VERIFIED_EXPLANATION.fullmatch(answer.strip()):
                explanation = answer.strip().removesuffix(".") + "."
            else:
                logger.info("Internet demo: fallback after response validation")
    amount = f"{MINIMUM_TOPUP:.2f}".replace(".", ",") + " ₽"
    yield {"type": "message", "text": f"Демонстрационный пример: {explanation} {NEXT_STEP}"}
    yield {"type": "card", "title": "Пример пополнения (не данные абонента)",
           "rows": [{"label": "Пример суммы", "value": amount}], "buttons": []}
