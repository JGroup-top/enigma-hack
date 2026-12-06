"""Explain confirmed charges while keeping the billing card and actions intact."""
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import re

from .money_questions import DISPUTE
from .wording import request_verified_wording


DETAILS_REQUEST = re.compile(
    r"\b(?:(?:почему|за что) (?:у меня )?(?:списали|списались|списалось|сняли)|что за списание"
    r"|(?:покаж\w*|провер\w*|хочу) (?:мне )?детализац\w*)\b",
    re.IGNORECASE,
)
AMOUNT_VALUE = re.compile(r"\d+,\d{2} ₽")
DATE_VALUE = re.compile(r"(?:\d{4}-\d{2}-\d{2}|\d{2}\.\d{2}\.\d{4})(?:[T ][\d:.+Z-]+)?")
CHARGE_PREFIX = r"(?:(?:по (?:данным )?детализации|согласно детализации),? )?"
CHARGE_AMOUNT = r"(?:списали|сняли|списано|было списано) \{AMOUNT\}"
CHARGE_OPERATION = r"за (?:операцию |услугу )?«\{OPERATION\}»"
UNDATED_TEMPLATE = re.compile(rf"{CHARGE_PREFIX}{CHARGE_AMOUNT} {CHARGE_OPERATION}\.?", re.IGNORECASE)
DATED_TEMPLATE = re.compile(
    rf"{CHARGE_PREFIX}(?:\{{DATE\}} {CHARGE_AMOUNT} {CHARGE_OPERATION}"
    rf"|{CHARGE_AMOUNT} {CHARGE_OPERATION} (?:от |за )?\{{DATE\}})\.?",
    re.IGNORECASE,
)
REPEATED_TEMPLATE = re.compile(
    rf"{CHARGE_PREFIX}(?:(?:в детализации (?:есть|видно) |было )?несколько списаний"
    r"|несколько раз (?:списали|сняли)) по \{AMOUNT\} "
    r"за (?:(?:одну и ту же )?(?:операцию |услугу ))?«\{OPERATION\}»\.?",
    re.IGNORECASE,
)
PLACEHOLDER = re.compile(r"\{(OPERATION|AMOUNT|DATE)\}", re.IGNORECASE)


@dataclass(frozen=True)
class Charge:
    operation: str
    amount: str
    date: str = ""
    repeated: bool = False


def asks_for_charge_details(message: str) -> bool:
    return bool(DETAILS_REQUEST.search(message) and not DISPUTE.search(message))


def charge_from_row(row: dict) -> Charge:
    label = row["label"]
    operation, separator, date = label.rpartition(" · ")
    if separator and operation and DATE_VALUE.fullmatch(date):
        return Charge(operation, row["value"], date)
    return Charge(label, row["value"])


def charge_for_reply(reply: dict) -> Charge | None:
    if reply.get("type") != "card" or reply.get("title") != "Операции из детализации":
        return None
    # Additional rows describe service actions. Only operation rows have an amount as the whole value.
    charges = [charge_from_row(row) for row in reply["rows"] if AMOUNT_VALUE.fullmatch(row["value"])]
    if len(charges) == 1:
        return charges[0]
    if len(charges) > 1:
        same_charge = {(charge.operation, charge.amount) for charge in charges}
        if len(same_charge) == 1:
            operation, amount = charges[0].operation, charges[0].amount
            return Charge(operation, amount, repeated=True)
    return None


def charge_wording(has_date: bool, repeated: bool) -> tuple[str, re.Pattern[str]]:
    if repeated:
        return (
            "В детализации есть несколько одинаковых списаний. Напиши, что списывали по одной "
            "и той же сумме за одну операцию. Не называй количество и даты. "
            "Пример: По детализации было несколько списаний по {AMOUNT} за «{OPERATION}».",
            REPEATED_TEMPLATE,
        )
    if has_date:
        return (
            "В детализации подтверждено одно списание. Сохрани {DATE} для подтверждённой даты. "
            "Пример: По детализации {DATE} списали {AMOUNT} за операцию «{OPERATION}».",
            DATED_TEMPLATE,
        )
    return (
        "В детализации подтверждено одно списание. "
        "Пример: По детализации списали {AMOUNT} за операцию «{OPERATION}».",
        UNDATED_TEMPLATE,
    )


async def explain_charge(
    charge: Charge, call_model: Callable[[list[dict]], Awaitable[str]],
) -> str | None:
    instructions, pattern = charge_wording(bool(charge.date), charge.repeated)
    prompt = [
        {"role": "system", "content": "Ты редактор коротких ответов поддержки Мотива."},
        {"role": "user", "content": (
            "Напиши одно предложение для абонента. Сохрани {AMOUNT} для суммы и «{OPERATION}» для названия. "
            "Не добавляй цифры, валюту, ссылки или советы. Верни только предложение. "
            + instructions
        )},
    ]
    wording = await request_verified_wording(call_model, prompt, pattern, log_context="Charge explanation")
    if wording is None:
        return None
    values = {"OPERATION": charge.operation, "AMOUNT": charge.amount, "DATE": charge.date}
    return PLACEHOLDER.sub(lambda slot: values[slot[1].upper()], wording)
