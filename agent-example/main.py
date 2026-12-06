"""MOTIV chat entry point: SSE routing and read-only billing."""
import json
import os
import re

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from ai_support.apn_help import apn_answer, apn_help_reply
from ai_support.billing_reply import explain_billing_reply, unpaid_topup_for_reply
from ai_support.charge_explanation import charge_for_reply, explain_charge
from ai_support.internet_demo import internet_demo_events
from ai_support.model import LanguageModel
from ai_support.money_questions import money_clarification
from ai_support.payment_reply import payment_history_reply
from ai_support.roaming import roaming_answer
from ai_support.support_scope import detect_support_scope, off_topic_reply
from billing_rules import Billing, respond, route, safe_url
import routing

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
    intent, fields = local_route if scope == "mixed" else await routing.select_route(
        msg.message, msg.history, local_route, call_model=llm if model.configured else None,
    )
    if intent == "money_clarify":
        yield money_clarification()
        return
    if intent == "roaming":
        yield {"type": "message", "text": await roaming_answer(msg.message, token, stand)}
        return
    if intent == "apn_help":
        yield {"type": "message", "text": await apn_help_reply(msg.message, token, stand)}
        return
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
    if intent == "payment_status":
        yield payment_history_reply(billing)
        return
    links = {"regional": "https://whitelist.motivtelecom.ru/"}
    cooldown_url = safe_url(os.getenv("MOTIV_COOLDOWN_URL"), STAND_URL)
    if cooldown_url:
        links["cooldown"] = cooldown_url
    result = respond(billing, intent, msg.message, fields, links)
    if intent == "internet" and billing.diagnosis() == "apn":
        yield {"type": "status", "label": "Ищу настройки APN в базе знаний…"}
        instructions = await apn_answer(msg.message, token, stand)
        if instructions is not None:
            result = {**result, "text": f"По биллингу ограничений не найдено. {instructions}"}
    topup = unpaid_topup_for_reply(intent, billing, result) if model.configured else None
    charge = charge_for_reply(result) if model.configured and intent == "charges" else None
    if topup is not None:
        yield {"type": "status", "label": "Формулирую ответ…"}
        result = await explain_billing_reply(result, topup, llm)
    elif charge is not None:
        yield {"type": "status", "label": "Формулирую ответ…"}
        explanation = await explain_charge(charge, llm)
        if explanation is not None:
            yield {"type": "message", "text": explanation}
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
