"""Validate model wording before presenting confirmed billing facts."""
import asyncio
from collections.abc import Awaitable, Callable
from decimal import Decimal
import logging
import re

from billing_rules import rub


logger = logging.getLogger("uvicorn.error")
PACKAGE_CLAUSE = (r"(?:ваш )?(?:пакет (?:мобильного )?интернета|интернет-пакет"
                  r"|(?:(?:доступный|мобильный) )?(?:интернет-)?трафик) "
                  r"(?:закончился|исчерпан|израсходован)")
FEE_CLAUSE = (r"(?:абонплата|абонентская плата|плата за тариф) "
              r"(?:(?:ещ[её]|пока) )?не (?:списалась|(?:была )?(?:списана|снята))")
CLAUSE_SEPARATOR = r"(?:\. +|, +|,? +(?:а|и) +)"
DIAGNOSIS = (
    rf"(?:интернет (?:не работает|перестал работать), потому что )?"
    rf"(?:{PACKAGE_CLAUSE}{CLAUSE_SEPARATOR}{FEE_CLAUSE}"
    rf"|{FEE_CLAUSE}{CLAUSE_SEPARATOR}{PACKAGE_CLAUSE})"
)
VERIFIED_EXPLANATION = re.compile(rf"{DIAGNOSIS}\.?", re.IGNORECASE)
TOPUP_TEMPLATE = re.compile(
    DIAGNOSIS + r"\.\s+"
    r"(?:баланс(?: составляет)?|на (?:вашем )?балансе)[: —–-]* \{BALANCE\}"
    r"(?:\.\s+|,\s+(?:а\s+)?)"
    r"(?:абонплата|абонентская плата|плата(?: за тариф)?)(?: составляет)?[: —–-]* \{FEE\}[.,]\s+"
    r"(?:поэтому )?(?:(?:пополните|пополнить)(?: (?:сч[её]т|баланс))? минимум на"
    r"|минимальная сумма пополнения[: —–-]*) \{TOPUP\}\.\s+"
    r"после пополнения включите и выключите авиарежим\.?",
    re.IGNORECASE,
)
PLACEHOLDER = re.compile(r"\{(BALANCE|FEE|TOPUP)\}", re.IGNORECASE)
FACTS = "Факты: «Пакет интернета исчерпан. Абонентская плата не списалась». "


def validate_wording(answer: object, pattern: re.Pattern[str]) -> str | None:
    if not isinstance(answer, str):
        return None
    text = answer.strip()
    if pattern.fullmatch(text):
        return text.removesuffix(".") + "."
    return None


async def verified_text(
    call_model: Callable[[list[dict]], Awaitable[str]],
    instructions: str,
    pattern: re.Pattern[str],
) -> str | None:
    prompt = [
        {"role": "system", "content": "Ты редактор коротких сообщений. Перефразируй факты без выводов и пояснений."},
        {"role": "user", "content": FACTS + instructions},
    ]
    try:
        answer = await asyncio.wait_for(call_model(prompt), timeout=5)
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError, ImportError) as error:
        logger.info("Internet explanation: fallback after model error (%s)", type(error).__name__)
        return None
    wording = validate_wording(answer, pattern)
    if wording is not None:
        logger.info("Internet explanation: verified model explanation")
    else:
        logger.info("Internet explanation: fallback after response validation")
    return wording


async def explain_unpaid(call_model: Callable[[list[dict]], Awaitable[str]]) -> str | None:
    return await verified_text(
        call_model,
        "Перефразируй факты для абонента не более чем в десяти словах. "
        "Назови «пакет интернета» или «трафик» и скажи «закончился» или «исчерпан». "
        "Затем скажи, что «абонплата не списалась» или «абонентская плата не списалась». "
        "Верни только два утверждения. Пример: Трафик закончился. Абонплата не списалась.",
        VERIFIED_EXPLANATION,
    )


async def explain_unpaid_topup(
    call_model: Callable[[list[dict]], Awaitable[str]],
    *,
    balance: Decimal,
    fee: Decimal,
    minimum: Decimal,
) -> str | None:
    template = await verified_text(
        call_model,
        "Составь короткий ответ абоненту по форме ниже. Сформулируй причину простыми словами, "
        "затем укажи баланс, абонплату и минимальное пополнение в этом порядке. "
        "Оставь {BALANCE}, {FEE} и {TOPUP} дословно, по одному разу, без цифр и обозначений валюты. "
        "Закончи дословно: «После пополнения включите и выключите авиарежим.» "
        "Верни только текст без кавычек, Markdown и дополнительных шагов. "
        "Пример формы: Интернет-пакет исчерпан, а абонплата не списалась. "
        "На балансе {BALANCE}, а абонплата составляет {FEE}. "
        "Поэтому пополните баланс минимум на {TOPUP}. После пополнения включите и выключите авиарежим.",
        TOPUP_TEMPLATE,
    )
    if template is None:
        return None
    amounts = {"BALANCE": rub(balance), "FEE": rub(fee), "TOPUP": rub(minimum)}
    return PLACEHOLDER.sub(lambda slot: amounts[slot[1].upper()], template)
