"""MOTIV chat entry point: SSE routing and read-only billing."""
import asyncio
import json
import os
import re

import httpx
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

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
    message: str
    history: list[dict] = Field(default_factory=list)


def sse(ev: dict) -> str:
    return f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"


async def stand(method: str, path: str, token: str, **kw) -> dict:
    # Повторять можно лишь чтение: повтор POST после таймаута способен создать действие дважды.
    timeout = httpx.Timeout(12, connect=3, read=8, write=3, pool=3)
    transport = kw.pop("transport", None)
    async with httpx.AsyncClient(base_url=STAND_URL, timeout=timeout, transport=transport) as c:
        for attempt in range(2 if method.upper() == "GET" else 1):
            try:
                r = await c.request(method, path, headers={"Authorization": token}, **kw)
                if r.status_code in (502, 503, 504) and attempt == 0 and method.upper() == "GET":
                    await asyncio.sleep(.2)
                    continue
                r.raise_for_status()
                data = r.json()
                if not isinstance(data, dict) or (path == "/profile" and
                    not isinstance(data.get("billing"), dict)):
                    raise ValueError("Invalid billing response")
                return data
            except (httpx.TimeoutException, httpx.ConnectError):
                if attempt or method.upper() != "GET":
                    raise
                await asyncio.sleep(.2)


# Классы из files/intents.md. Остальные намерения пока не подключены.
BILLING_ROUTES = {
    1: ("internet", ()), 2: ("facts", ("tariff",)), 4: ("charges", ()),
    7: ("internet", ()), 9: ("service", ()), 12: ("facts", ("date",)),
    13: ("facts", ("packs",)), 14: ("service", ()), 15: ("facts", ("balance",)),
}


async def select_route(msg: ChatIn, local_route):
    # Явное правило важнее вероятностной метки: один класс модели, например,
    # не может представить запрос сразу баланса, тарифа и остатков.
    if local_route[0] != "clarify":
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
        return "clarify", ()
    return BILLING_ROUTES.get(prediction.intent_id, ("unsupported", ()))


async def handle(msg: ChatIn, token: str):
    local_route = route(msg.message)
    yield {"type": "status", "label": "Проверяю запрос…"}
    if local_route[0] == "number":
        yield respond(None, "number", msg.message)
        return
    if msg.message.strip().casefold() == "/demo-internet" and INTERNET_DEMO_MODE in {"fixture", "model"}:
        async for event in internet_demo_events(llm if INTERNET_DEMO_MODE == "model" else None):
            yield event
        return
    intent, fields = await select_route(msg, local_route)
    if intent == "clarify":
        yield respond(None, intent, msg.message)
        return
    if intent == "handoff":
        yield {"type": "handoff", "intent": str(next(iter(fields))) if fields else "operator_request",
               "question": msg.message, "checked": [],
               "summary": "Вопрос требует оператора; действие не выполнялось."}
        return
    if intent == "unsupported":
        yield {"type": "message", "text": "Этот вопрос пока не могу обработать. Уточните, что нужно проверить по тарифу, балансу или интернету."}
        return
    yield {"type": "status", "label": "Проверяю данные биллинга…"}
    profile = await stand("GET", "/profile", token)
    if not isinstance(profile, dict) or not isinstance(profile.get("billing"), dict):
        raise ValueError("Invalid billing profile")
    billing = Billing(profile)
    links = {"regional": "https://whitelist.motivtelecom.ru/"}
    cooldown_url = safe_url(os.getenv("MOTIV_COOLDOWN_URL"), STAND_URL)
    if cooldown_url:
        links["cooldown"] = cooldown_url
    yield respond(billing, intent, msg.message, fields, links)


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
