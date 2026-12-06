"""Resolve an explicit, optional top-up without initiating payment."""
from decimal import Decimal
import re

from billing_rules import message, rub
from context_routes import last_pair

MAX_TOPUP = Decimal(15000)
ASK_AMOUNT = "На какую сумму хотите пополнить баланс?"
ACTION = re.compile(r"\b(?:пополни(?:ть|те|м)?|пополню|закинуть|закинь|внести|внеси)\b")
NO_ACTION = re.compile(
    r"\b(?:не хочу|не надо|не нужно|не пополняй\w*|не пополнить|хотел\w*|уже|вчера|"
    r"последн\w*|сколько|зачем|почему|за что|когда|можно ли|если|отмен\w*|возврат\w*)\b"
)
AMOUNT = r"[+-]?(?:[0-9]{1,3}(?: [0-9]{3})+|[0-9]+)(?:[.,][0-9]+)?(?:\s*[кk])?"
RUB = r"(?:\s*(?:₽|руб(?:л(?:ей|я|ь))?\.?|р\.?))?"
EXACT = re.compile(rf"(?:на\s+)?(?P<amount>{AMOUNT}){RUB}[!?]?", re.IGNORECASE)
TAIL = re.compile(rf"^(?:\D*?)(?P<amount>{AMOUNT}){RUB}(?:\s+пожалуйста)?[!?]?$", re.IGNORECASE)
RANGE = "Введите сумму от **1 ₽ до 15 000 ₽**, не больше двух знаков после запятой."


def requested_topup(question: str, history: list[dict], local_intent: str):
    """Return no route, a request to choose a sum, or one exact authorized candidate."""
    if local_intent not in {"topup", "clarify", "facts"} or NO_ACTION.search(question):
        return None
    _, reply = last_pair(history)
    if (reply.startswith(ASK_AMOUNT) or reply.startswith("Сумма должна быть") or
            reply.startswith("Вам доступно пополнение максимум") or
            reply.startswith("Пополнить баланс на **")) and (found := EXACT.fullmatch(question)):
        return ("amount", found["amount"])
    action = ACTION.search(question)
    if not action:
        return None
    tail = question[action.end():].strip()
    if found := TAIL.fullmatch(tail):
        return ("amount", found["amount"])
    if not tail or re.fullmatch(r"(?:мой\s+)?(?:баланс|счет)(?:[.!?]|\s+пожалуйста[.!?]?)?", tail):
        return ("choose", None)
    if local_intent == "topup" and (re.search(r"\d", tail) or re.match(r"(?:баланс\s+)?на\b", tail)):
        return ("invalid", None)
    return None


def topup_reply(bill, request):
    kind, raw = request
    left = min(MAX_TOPUP, bill.left) if bill.left is not None else MAX_TOPUP
    if left < 1:
        return message("Лимит пополнения исчерпан. Сейчас нельзя создать ссылку.")
    if kind == "choose":
        return message(f"{ASK_AMOUNT} Введите её в чате или в форме. Доступно до {rub(left)}.",
                       [{"kind": "topup", "label": "Ввести сумму"}])
    amount = None
    if kind == "amount":
        value = raw.replace(" ", "").replace(",", ".")
        mult = Decimal(1000) if value.endswith(("к", "k")) else Decimal(1)
        if mult != 1:
            value = value[:-1]
        if len(value) <= 24 and len(value.partition(".")[2]) <= 2:
            amount = Decimal(value) * mult
    if amount is None or not 1 <= amount <= MAX_TOPUP or amount != amount.quantize(Decimal("0.01")):
        return message("Сумма должна быть указана однозначно. " + RANGE)
    if amount > left:
        return message(f"Вам доступно пополнение максимум на **{rub(left)}**. Введите другую сумму.")
    return message(f"Пополнить баланс на **{rub(amount)}**? Откройте форму и проверьте сумму. "
                   "Оплату вы подтверждаете отдельно.",
                   [{"kind": "topup", "label": f"Пополнить на {rub(amount)}", "amount": float(amount)}])
