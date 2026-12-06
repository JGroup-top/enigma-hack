"""Prepare and decorate billing replies without changing subscriber actions."""
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from decimal import Decimal

from billing_rules import Billing

from .internet_explanation import explain_unpaid_topup


@dataclass(frozen=True)
class UnpaidTopup:
    balance: Decimal
    fee: Decimal
    minimum: Decimal


def unpaid_topup_for_reply(intent: str, billing: Billing, reply: dict) -> UnpaidTopup | None:
    if intent != "internet" or billing.diagnosis() != "unpaid":
        return None
    minimum = billing.minimum("unpaid")
    if minimum is None or billing.balance is None or billing.abon is None:
        return None
    # Billing owns the floor and limits, including the response when payment is unavailable.
    if any(button["kind"] == "topup" and button["amount"] == float(minimum)
           for button in reply.get("buttons", ())):
        return UnpaidTopup(billing.balance, billing.abon, minimum)
    return None


async def explain_billing_reply(
    reply: dict, topup: UnpaidTopup, call_model: Callable[[list[dict]], Awaitable[str]],
) -> dict:
    wording = await explain_unpaid_topup(
        call_model, balance=topup.balance, fee=topup.fee, minimum=topup.minimum,
    )
    return {**reply, "text": wording} if wording is not None else reply
