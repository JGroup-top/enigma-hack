"""MOTIV chat entry point: SSE routing and read-only billing."""
import json
import os
import re

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ai_support.billing_reply import explain_billing_reply, unpaid_topup_for_reply
from ai_support.intent_fallback import resolve_uncertain_intent
from ai_support.internet_demo import internet_demo_events
from ai_support.model import LanguageModel
from ai_support.support_scope import detect_support_scope, off_topic_reply
from billing_rules import Billing, respond, route, safe_url
from classifier import classify

STAND_URL = os.getenv("STAND_URL", "http://localhost:8080").rstrip("/")
# Модель — ваша, любая с OpenAI-совместимым интерфейсом (организаторы модель не выдают).
# Меняется тремя переменными в .env: адрес API (…/v1), ключ и имя модели.
INTERNET_DEMO_MODE = os.getenv("INTERNET_DEMO_MODE", "")
model = LanguageModel.from_environment()

app = FastAPI(title="Агент МОТИВ")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class ChatIn(BaseModel):
    message: str
    history: list[dict] = Field(default_factory=list)


def sse(ev: dict) -> str:
    return f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"


async def stand(method: str, path: str, token: str, **kw) -> dict:
    async with httpx.AsyncClient(base_url=STAND_URL, timeout=15) as c:
        r = await c.request(method, path, headers={"Authorization": token}, **kw)
        r.raise_for_status()
        return r.json()


# Классы из files/intents.md. Остальные намерения пока не подключены.
BILLING_ROUTES = {
    1: ("internet", ()), 2: ("facts", ("tariff",)), 4: ("charges", ()),
    7: ("internet", ()), 9: ("service", ()), 12: ("facts", ("date",)),
    13: ("facts", ("packs",)), 14: ("service", ()), 15: ("facts", ("balance",)),
}
FALLBACK_INTENTS = {"internet": 1, "balance": 15}


async def select_route(msg: ChatIn, local_route):
    # Явные сценарии биллинга, для которых у модели нет отдельной метки.
    if local_route[0] in {"topup", "available", "apn_failed"}:
        return local_route
    if not os.getenv("ENGINE_URL", "").strip():
        return local_route
    try:
        threshold = float(os.getenv("ENGINE_THRESHOLD", "0"))
    except ValueError:
        return "clarify", ()
    prediction = await classify(msg.message, msg.history, threshold=threshold)
    if prediction.decision == "handoff":
        return "handoff", (prediction.intent_id,)
    if prediction.decision != "self" or prediction.intent_id == 0:
        intent = await resolve_uncertain_intent(
            prediction, local_route[0], msg.message, llm if model.configured else None,
        )
        if intent in FALLBACK_INTENTS:
            return BILLING_ROUTES[FALLBACK_INTENTS[intent]]
        return "clarify", ()
    return BILLING_ROUTES.get(prediction.intent_id, ("unsupported", ()))


async def handle(msg: ChatIn, token: str):
    local_route = route(msg.message)
    if local_route[0] == "number":
        yield respond(None, "number", msg.message)
        return
    yield {"type": "status", "label": "Проверяю запрос…"}
    scope = detect_support_scope(msg.message, local_route[0])
    if scope == "off_topic":
        yield {"type": "message", "text": await off_topic_reply(llm if model.configured else None)}
        return
    intent, fields = local_route if scope == "mixed" else await select_route(msg, local_route)
    if intent == "clarify":
        yield respond(None, intent, msg.message)
        return
    if intent == "handoff":
        yield {"type": "handoff", "intent": str(fields[0]) if fields else "operator_request",
               "question": msg.message, "checked": [],
               "summary": "Вопрос требует оператора; действие не выполнялось."}
        return
    if intent == "unsupported":
        yield {"type": "message", "text": "Этот вопрос пока не могу обработать. Уточните, что нужно проверить по тарифу, балансу или интернету."}
        return
    if intent == "internet" and INTERNET_DEMO_MODE in {"fixture", "model"} and msg.message.strip().casefold().rstrip(".!?") == "не работает интернет":
        async for event in internet_demo_events(llm if INTERNET_DEMO_MODE == "model" else None):
            yield event
        return
    yield {"type": "status", "label": "Проверяю данные биллинга…"}
    profile = await stand("GET", "/profile", token)
    billing = Billing(profile)
    links = {"regional": "https://whitelist.motivtelecom.ru/"}
    cooldown_url = safe_url(os.getenv("MOTIV_COOLDOWN_URL"), STAND_URL)
    if cooldown_url:
        links["cooldown"] = cooldown_url
    result = respond(billing, intent, msg.message, fields, links)
    topup = unpaid_topup_for_reply(intent, billing, result) if model.configured else None
    if topup is not None:
        yield {"type": "status", "label": "Формулирую ответ…"}
        result = await explain_billing_reply(result, topup, llm)
    yield result


async def llm(messages: list[dict]) -> str:
    """Run a completion through the configured provider."""
    return await model.complete(messages)


@app.post("/chat")
async def chat(body: ChatIn, authorization: str = Header(...)):
    if not re.fullmatch(r"Bearer [^\s]+", authorization, re.IGNORECASE):
        raise HTTPException(status_code=401, detail="Требуется Bearer-токен.")

    async def stream():
        try:
            async for ev in handle(body, authorization):
                yield sse(ev)
        except httpx.HTTPStatusError as e:
            err = "Сессия истекла. Войдите снова." if e.response.status_code == 401 else "Биллинг временно недоступен. Попробуйте позже."
            yield sse({"type": "error", "text": err})
        except (httpx.RequestError, ValueError, TypeError):
            yield sse({"type": "error", "text": "Не удалось получить данные биллинга. Попробуйте позже."})
    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/chat/proactive")
async def proactive(authorization: str = Header(...)):
    return None   # верните {"title", "text", "message", "button"}, чтобы показать плашку на главной


@app.get("/health")
def health():
    return {"ok": True}
