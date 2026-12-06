"""Choose a route before accessing subscriber data or executing an action."""

from collections.abc import Awaitable, Callable, Collection
import os

from ai_support.apn_help import is_apn_question
from ai_support.billing_followup import resolve_billing_followup
from ai_support.charge_explanation import asks_for_charge_details
from ai_support.intent_fallback import resolve_uncertain_intent
from ai_support.money_questions import DISPUTE, explicit_money_route, resolve_uncertain_money
from ai_support.roaming import is_roaming_question
from classifier import FALLBACK, classify

Route = tuple[str, Collection[str | int]]
ModelCall = Callable[[list[dict]], Awaitable[str]]


# Классы из files/intents.md. Остальные намерения пока не подключены.
BILLING_ROUTES = {
    1: ("internet", ()), 2: ("facts", ("tariff",)), 4: ("charges", ()),
    5: ("payment_status", ()), 7: ("internet", ()), 9: ("service", ()), 10: ("roaming", ()), 12: ("facts", ("date",)),
    13: ("facts", ("packs",)), 14: ("service", ()), 15: ("facts", ("balance",)),
}
FALLBACK_INTENTS = {"internet": 1, "balance": 15}


async def select_route(
    message: str,
    history: list[dict],
    local_route: Route,
    *,
    call_model: ModelCall | None,
) -> Route:
    if local_route[0] in {"charges", "handoff"} and DISPUTE.search(message):
        return "handoff", ()
    money_route = explicit_money_route(message, local_route[0])
    if money_route is not None:
        return money_route, ()
    # Явные сценарии биллинга, для которых у модели нет отдельной метки.
    if local_route[0] in {"topup", "available", "apn_failed"}:
        return local_route
    if local_route[0] == "charges" and asks_for_charge_details(message):
        return local_route
    if is_apn_question(message, local_route[0]):
        return "apn_help", ()
    if is_roaming_question(message, history, local_route[0]):
        return "roaming", ()
    if local_route[0] == "clarify":
        followup = await resolve_billing_followup(message, history, call_model)
        if followup == "tariff_price":
            return "facts", ("tariff",)
        if followup == "clarify":
            return "clarify", ()
    if not os.getenv("ENGINE_URL", "").strip():
        return local_route
    try:
        threshold = float(os.getenv("ENGINE_THRESHOLD", "0"))
    except ValueError:
        return "clarify", ()
    prediction = await classify(message, history, threshold=threshold)
    if prediction.decision == "handoff":
        return "handoff", (prediction.intent_id,)
    if prediction.decision != "self" or prediction.intent_id == 0:
        if prediction.intent_id in {0, 4, 5}:
            money_route = await resolve_uncertain_money(
                message, local_route[0], call_model if prediction is not FALLBACK else None,
            )
            if money_route is not None:
                return money_route, ()
        intent = await resolve_uncertain_intent(
            prediction, local_route[0], message, call_model,
        )
        if intent in FALLBACK_INTENTS:
            return BILLING_ROUTES[FALLBACK_INTENTS[intent]]
        return "clarify", ()
    return BILLING_ROUTES.get(prediction.intent_id, ("unsupported", ()))
