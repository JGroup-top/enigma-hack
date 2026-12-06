"""Present the payment records already available in the subscriber's profile."""
from billing_rules import Billing, card, message, number, operator, records, rub, text


def payment_history_reply(billing: Billing) -> dict:
    rows = []
    for payment in records(billing.billing.get("payment")):
        amount = number(payment.get("sum"))
        if amount is None or amount <= 0:
            continue
        rows.append((text(payment.get("date")) or "Дата не указана", rub(amount)))
        if len(rows) == 3:
            break
    button = operator("Абонент хочет проверить, зачислилось ли пополнение.")
    if not rows:
        return message("В доступной истории профиля нет записей о пополнениях. Могу передать вопрос оператору.",
                       [button])
    return card("Пополнения в профиле", rows, [button])
