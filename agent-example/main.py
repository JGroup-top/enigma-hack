"""Пример бэкенда агента: показывает протокол «приложение ↔ агент ↔ стенд». Кейс НЕ решает.

    POST /chat  {message, history}  Authorization: Bearer <токен абонента>  →  SSE-поток событий
    POST /chat/proactive            (необязательно) подсказка на главном экране

Замените handle() своей логикой: классификатор намерений, правила диагностики, LLM и т. д.
Токен абонента пробрасывается на стенд как есть — агент видит только этого абонента.
Модель — ваша: любая с OpenAI-совместимым интерфейсом (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL в .env).
"""
import json
import os

import httpx
from fastapi import FastAPI, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from billing_rules import Billing, respond, route, safe_url

STAND_URL = os.getenv("STAND_URL", "http://localhost:8080").rstrip("/")
# Модель — ваша, любая с OpenAI-совместимым интерфейсом (организаторы модель не выдают).
# Меняется тремя переменными в .env: адрес API (…/v1), ключ и имя модели.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")

app = FastAPI(title="Пример агента")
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
    intent, fields = route(msg.message)
    if intent in {"clarify", "number"}:
        yield respond(None, intent, msg.message)
        return
    yield {"type": "status", "label": "Проверяю данные биллинга…"}
    profile = await stand("GET", "/profile", token)
    billing = Billing(profile)
    links = {"regional": "https://whitelist.motivtelecom.ru/"}
    cooldown_url = safe_url(os.getenv("MOTIV_COOLDOWN_URL"), STAND_URL)
    if cooldown_url:
        links["cooldown"] = cooldown_url
    yield respond(billing, intent, msg.message, fields, links)


async def llm(messages: list[dict]) -> str:
    """Вызов вашей модели (OpenAI-совместимый /chat/completions). Замените, если у модели другой API."""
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


@app.post("/chat")
async def chat(body: ChatIn, authorization: str = Header(...)):
    async def stream():
        try:
            async for ev in handle(body, authorization):
                yield sse(ev)
        except httpx.HTTPStatusError as e:   # ошибка стенда (ошибки модели приходят как RuntimeError из llm())
            err = "Сессия истекла. Войдите снова." if e.response.status_code == 401 else "Биллинг временно недоступен. Попробуйте позже."
            yield sse({"type": "error", "text": err})
        except (httpx.RequestError, ValueError, TypeError):
            yield sse({"type": "error", "text": "Не удалось получить данные биллинга. Попробуйте позже."})
    return StreamingResponse(stream(), media_type="text/event-stream")


@app.post("/chat/proactive")
async def proactive(authorization: str = Header(...)):
    return None   # верните {"title", "text", "message", "button"}, чтобы показать плашку на главной


@app.get("/health")
def health():
    return {"ok": True}
