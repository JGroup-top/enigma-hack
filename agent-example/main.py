"""MOTIV chat entry point: SSE routing and read-only billing."""
import asyncio
import json
import math
import os
import re

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator

from ai_support.apn_help import apn_answer, apn_help_reply, is_apn_question
from ai_support.billing_reply import explain_billing_reply, unpaid_topup_for_reply
from ai_support.charge_explanation import charge_for_reply, explain_charge
from ai_support.money_questions import explicit_money_route
from ai_support.roaming import is_roaming_question, resolve_roaming, roaming_answer
from ai_support.route_fallback import model_route
from ai_support.social import REPLIES as SOCIAL_REPLIES, classify_social
from ai_support.support_scope import detect_support_scope, off_topic_reply
from ai_support.topup import requested_topup, topup_reply
from context_routes import AMBIGUOUS_MONEY, PAYMENT, followup, is_tariff_change, last_pair, normalize, unlimited_request
from billing_rules import Billing, respond, route, safe_url
from classifier import classify
from gigachat_client import GigaChatClient
from internet_demo import internet_demo_events

STAND_URL = os.getenv("STAND_URL", "http://localhost:8080").rstrip("/")
# Модель — ваша, любая с OpenAI-совместимым интерфейсом (организаторы модель не выдают).
# Меняется тремя переменными в .env: адрес API (…/v1), ключ и имя модели.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")
INTERNET_DEMO_MODE = os.getenv("INTERNET_DEMO_MODE", "")
GIGACHAT_CREDENTIALS = os.getenv("GIGACHAT_CREDENTIALS", "")
gigachat = (GigaChatClient(GIGACHAT_CREDENTIALS, os.getenv("GIGACHAT_SCOPE") or "GIGACHAT_API_PERS",
                           os.getenv("GIGACHAT_CA_PEM", "")) if GIGACHAT_CREDENTIALS else None)

app = FastAPI(title="Агент МОТИВ")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[dict] = Field(default_factory=list)

    @field_validator("history", mode="before")
    @classmethod
    def clean_history(cls, value):
        if not isinstance(value, list):
            return value  # Pydantic rejects invalid input types.
        return [
            {"role": item["role"], "content": item["content"][:2000]}
            for item in value[-24:]
            if isinstance(item, dict) and item.get("role") in ("user", "assistant")
            and isinstance(item.get("content"), str)
        ]


def sse(ev: dict) -> str:
    return f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"


async def stand(method: str, path: str, token: str, **kw) -> dict:
    # Enforce the chat's read-only boundary, even if a future route is incorrect.
    if method.upper() != "GET" or path not in {"/profile", "/kb/search"}:
        raise ValueError("Unsupported billing operation")
    timeout = httpx.Timeout(12, connect=3, read=8, write=3, pool=3)
    transport = kw.pop("transport", None)
    async with httpx.AsyncClient(base_url=STAND_URL, timeout=timeout, transport=transport) as c:
        for attempt in range(2):
            try:
                r = await c.get(path, headers={"Authorization": token}, **kw)
                if r.status_code in (502, 503, 504) and attempt == 0:
                    await asyncio.sleep(.2)
                    continue
                r.raise_for_status()
                data = r.json()
                if not isinstance(data, dict) or (path == "/profile" and
                    not isinstance(data.get("billing"), dict)):
                    raise ValueError("Invalid billing response")
                return data
            except (httpx.TimeoutException, httpx.ConnectError):
                if attempt:
                    raise
                await asyncio.sleep(.2)


# Классы из files/intents.md. Остальные намерения пока не подключены.
BILLING_ROUTES = {
    1: ("internet", ()), 2: ("facts", ("tariff",)), 4: ("charges", ()), 5: ("payment_status", ()),
    7: ("internet", ()), 9: ("service", ()), 12: ("facts", ("date",)),
    13: ("facts", ("packs",)), 14: ("service", ()), 15: ("facts", ("balance",)),
}


async def select_route(msg: ChatIn, local_route, call_model=None):
    # Explicit, deterministic routes take precedence. Low classifier confidence
    # is not permission to guess a billing action or create an operator ticket.
    if local_route[0] != "clarify":
        return local_route
    if not os.getenv("ENGINE_URL", "").strip():
        return await model_route(msg.message, call_model)
    try:
        threshold = float(os.getenv("ENGINE_THRESHOLD", "0"))
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Invalid threshold")
    except ValueError:
        return await model_route(msg.message, call_model)
    threshold = max(threshold, 0.60)
    prediction = await classify(msg.message, msg.history, threshold=threshold)
    if prediction.confidence < threshold or prediction.decision == "clarify" or prediction.intent_id == 0:
        return await model_route(msg.message, call_model)
    if prediction.decision == "handoff":
        return "offer_handoff", (prediction.intent_id,)
    route_result = BILLING_ROUTES.get(prediction.intent_id)
    if route_result:
        return route_result
    return await model_route(msg.message, call_model) if call_model else ("unsupported", ())


OPERATOR_PROMPT = "Чем могу помочь? Опишите вопрос, и я попробую помочь. Если нужен оператор, попросите ещё раз."
OPERATOR_REQUEST = re.compile(
    r"(?:(?:да|нет|тогда|все равно|все-таки|пожалуйста)[,.! ]+)*"
    r"(?:(?:(?:перевед(?:и|ите)|соедин(?:и|ите)|переключ(?:и|ите)|позов(?:и|ите)|"
    r"вызов(?:и|ите)|приглас(?:и|ите)|можно|хочу|нужен|нужна) +)"
    r"(?:меня +)?(?:(?:на|с|к) +)?(?:жив(?:ого|ой|ому) +|живым +)?"
    r")?(?:оператор(?:а|ом|у)?|специалист(?:а|ом|у)?)"
    r"(?:[, ]+пожалуйста)?[.!? ]*"
)


def operator_request(text: str) -> bool:
    return bool(OPERATOR_REQUEST.fullmatch(" ".join(text.casefold().replace("ё", "е").split())))


async def handle(msg: ChatIn, token: str):
    normalized = normalize(msg.message)
    local_route = route(normalized)
    yield {"type": "status", "label": "Проверяю запрос…"}
    if local_route[0] == "number":
        yield respond(None, "number", msg.message)
        return
    if operator_request(msg.message):
        previous_user, previous_reply = last_pair(msg.history)
        if previous_reply == OPERATOR_PROMPT and operator_request(previous_user):
            yield {"type": "handoff", "intent": "operator_request", "question": msg.message, "checked": [],
                   "summary": "Абонент повторно попросил оператора. Агент не менял услуги."}
        else:
            yield {"type": "message", "text": OPERATOR_PROMPT, "buttons": [
                {"kind": "reply", "label": "Позвать оператора", "text": "Позовите оператора"},
            ]}
        return
    configured = gigachat is not None or bool(LLM_BASE_URL and LLM_MODEL)
    if msg.message.strip().casefold() == "/demo-internet" and INTERNET_DEMO_MODE in {"fixture", "model"}:
        async for event in internet_demo_events(llm if INTERNET_DEMO_MODE == "model" else None):
            yield event
        return

    scope = detect_support_scope(normalized, local_route[0])
    if scope == "off_topic":
        yield {"type": "message", "text": await off_topic_reply(llm if configured else None)}
        return

    money = explicit_money_route(normalized, local_route[0])
    if local_route[0] == "handoff":
        intent, fields = local_route
    elif local_route[0] in {"clarify", "service", "facts"} and (subject := unlimited_request(normalized)):
        if subject == "unspecified":
            options = ("Хочу безлимитный интернет", "Хочу безлимитные звонки")
            yield {"type": "message", "text": "Вы хотите безлимитный интернет или безлимитные звонки?",
                   "buttons": [{"kind": "reply", "label": q, "text": q} for q in options]}
            return
        intent, fields = "unlimited", (subject,)
    elif is_tariff_change(normalized):
        intent, fields = "tariff_change", ()
    elif PAYMENT.search(normalized) or money == "payment_status":
        intent, fields = "payment_status", ()
    elif AMBIGUOUS_MONEY.fullmatch(normalized) or money == "money_clarify":
        choices = ("Проверьте пополнение", "Покажите детализацию списаний")
        yield {"type": "message", "text": "Возможно, вы имели в виду один из этих вариантов?",
               "buttons": [{"kind": "reply", "label": q, "text": q} for q in choices]}
        return
    elif (topup_request := requested_topup(normalized, msg.history, local_route[0])):
        intent, fields = "requested_topup", topup_request
    elif (is_roaming_question(normalized, msg.history, local_route[0])
          and (roaming := await resolve_roaming(normalized, msg.history, llm if configured else None))[0]):
        yield {"type": "status", "label": "Ищу условия роуминга в базе знаний…"}
        yield {"type": "message", "text": await roaming_answer(roaming[1], token, stand)}
        return
    elif is_apn_question(normalized, local_route[0]):
        yield {"type": "status", "label": "Ищу настройки APN в базе знаний…"}
        yield {"type": "message", "text": await apn_help_reply(normalized, token, stand)}
        return
    else:
        contextual = followup(normalized, msg.history)
        if contextual is None and local_route[0] == "clarify":
            social = await classify_social(normalized, llm if configured else None)
            if social in SOCIAL_REPLIES:
                yield {"type": "message", "text": SOCIAL_REPLIES[social]}
                return
            if social == "clarify":
                yield respond(None, "clarify", msg.message)
                return
        intent, fields = contextual or await select_route(msg, local_route, llm if configured else None)

    if intent == "tariff_change":
        yield {
            "type": "message",
            "text": "Хотите сменить тариф. В этом чате я не могу его поменять, но могу показать ваш текущий тариф или позвать оператора, чтобы он помог со сменой.",
            "buttons": [
                {"kind": "reply", "label": "Мой тариф", "text": "Какой у меня тариф?"},
                {"kind": "handoff", "label": "Позвать оператора", "intent": "tariff_change",
                 "question": msg.message, "summary": "Абонент хочет сменить тариф. Тариф не менялся."},
            ],
        }
        return
    if intent == "clarify":
        yield respond(None, intent, msg.message)
        return
    if intent == "offer_handoff":
        # A classifier suggestion alone must not create a ticket.
        yield {"type": "message", "text": "Я не уверен, что смогу решить этот вопрос. Позвать оператора?",
               "buttons": [{"kind": "handoff", "label": "Позвать оператора",
                            "summary": "Абонент запросил помощь оператора. Агент не менял услуги."}]}
        return
    if intent == "handoff":
        yield {"type": "handoff", "intent": str(next(iter(fields))) if fields else "operator_request",
               "question": msg.message, "checked": [],
               "summary": "Запрос требует рассмотрения оператором. Агент не проверял операции и не менял услуги."
                          if not fields else "Вопрос вне возможностей агента. Действия не выполнялись."}
        return
    if intent == "unsupported":
        yield {"type": "message", "text": "Этот вопрос пока не могу обработать. Уточните, что нужно проверить по тарифу, балансу или интернету."}
        return
    yield {"type": "status", "label": "Проверяю данные биллинга…"}
    profile = await stand("GET", "/profile", token)
    if not isinstance(profile, dict) or not isinstance(profile.get("billing"), dict):
        raise ValueError("Invalid billing profile")
    billing = Billing(profile)
    if intent == "requested_topup":
        yield topup_reply(billing, fields)
        return
    if intent == "payment_status":
        yield billing.payment_status()
        return
    links = {"regional": "https://whitelist.motivtelecom.ru/"}
    cooldown_url = safe_url(os.getenv("MOTIV_COOLDOWN_URL"), STAND_URL)
    if cooldown_url:
        links["cooldown"] = cooldown_url
    reply = respond(billing, intent, normalized, fields, links)
    if intent == "internet" and billing.diagnosis() == "apn":
        yield {"type": "status", "label": "Ищу настройки APN в базе знаний…"}
        answer = await apn_answer(normalized, token, stand)
        if answer:
            reply = {**reply, "text": f"По биллингу ограничений не найдено. {answer}"}
    if configured:
        topup = unpaid_topup_for_reply(intent, billing, reply)
        charge = charge_for_reply(reply) if intent == "charges" else None
        if topup is not None:
            yield {"type": "status", "label": "Формулирую ответ…"}
            reply = await explain_billing_reply(reply, topup, llm)
        elif charge is not None:
            explanation = await explain_charge(charge, llm)
            if explanation:
                yield {"type": "message", "text": explanation}
    yield reply


async def llm(messages: list[dict]) -> str:
    """Вызов вашей модели (OpenAI-совместимый /chat/completions). Замените, если у модели другой API."""
    if gigachat is not None:
        return await gigachat.complete(LLM_MODEL or "GigaChat-2", messages)
    if not LLM_BASE_URL or not LLM_MODEL:
        raise RuntimeError("Модель не настроена: задайте LLM_BASE_URL, LLM_API_KEY и LLM_MODEL в .env")
    headers = {"Authorization": f"Bearer {LLM_API_KEY}"} if LLM_API_KEY else {}
    try:
        async with httpx.AsyncClient(base_url=LLM_BASE_URL, timeout=120) as c:
            r = await c.post("/chat/completions", headers=headers,
                             json={"model": LLM_MODEL, "messages": messages, "temperature": 0.2})
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"] or ""
    except httpx.HTTPStatusError as e:
        raise RuntimeError(f"Модель ответила ошибкой {e.response.status_code}: {e.response.text[:200]}") from e
    except httpx.HTTPError as e:
        raise RuntimeError(f"Не удалось обратиться к модели ({LLM_BASE_URL}): {e}") from e


def require_bearer(authorization: str | None) -> str:
    if not authorization or not re.fullmatch(r"Bearer [^\s]+", authorization, re.IGNORECASE):
        raise HTTPException(status_code=401, detail="Требуется Bearer-токен.",
                            headers={"WWW-Authenticate": "Bearer"})
    return authorization


@app.post("/chat")
async def chat(body: ChatIn, authorization: str | None = Header(default=None)):
    token = require_bearer(authorization)

    async def stream():
        try:
            async for ev in handle(body, token):
                yield sse(ev)
        except httpx.HTTPStatusError as e:
            err = "Сессия истекла. Войдите снова." if e.response.status_code == 401 else "Биллинг временно недоступен. Попробуйте позже."
            yield sse({"type": "error", "text": err})
        except (httpx.RequestError, ValueError, TypeError):
            yield sse({"type": "error", "text": "Не удалось получить данные биллинга. Попробуйте позже."})
    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/chat/proactive")
async def proactive(authorization: str | None = Header(default=None)):
    require_bearer(authorization)
    return None   # верните {"title", "text", "message", "button"}, чтобы показать плашку на главной


@app.get("/health")
def health():
    return {"ok": True}
