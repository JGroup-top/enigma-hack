"""Use the operator's knowledge base for APN settings."""
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import re

import httpx

from billing_rules import APN, mapping, records


APN_TOPIC = re.compile(r"\bapn\b|\bточк\w*\s+доступа\b", re.IGNORECASE)
SETTINGS_REQUEST = re.compile(r"\b(?:как|где|какой|какую|настрой\w*|укаж\w*)\b", re.IGNORECASE)
STATIC_IP = re.compile(r"\bстатическ\w*\b", re.IGNORECASE)
APN_HOST = r"[a-z0-9-]+\.ycc\.ru"
ARTICLE_APN = re.compile(
    rf"\bточки\s+доступа\s+\(APN\)\s*:\s*(?P<default>{APN_HOST})\b"
    rf"(?:\s*,\s*(?P<static>{APN_HOST})\s*\(при заказанной услуге Публичный статический IP-адрес\))?",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ApnSettings:
    standard: str
    static: str | None
    article: str


def is_apn_question(question: str, local_intent: str) -> bool:
    return (
        local_intent in {"clarify", "facts"}
        and bool(APN_TOPIC.search(question))
        and bool(SETTINGS_REQUEST.search(question) or re.fullmatch(r"\s*APN\s*\??\s*", question, re.IGNORECASE))
    )


def extract_apn_settings(payload: dict) -> ApnSettings | None:
    for result in records(mapping(payload).get("results")):
        title = result.get("title")
        if not isinstance(title, str) or title.strip().casefold() != "мобильный интернет":
            continue
        article = result.get("text")
        if not isinstance(article, str):
            continue
        match = ARTICLE_APN.search(article)
        if match:
            return ApnSettings(match["default"], match["static"], title.strip())
    return None


async def apn_answer(question: str, token: str, stand: Callable[..., Awaitable[dict]]) -> str | None:
    static_requested = bool(STATIC_IP.search(question))
    try:
        payload = await stand("GET", "/kb/search", token,
                              params={"q": "inet.ycc.ru точка доступа APN", "limit": 5})
    except (httpx.HTTPError, ValueError, TypeError):
        return "Не удалось подтвердить APN для статического IP в базе знаний Мотива." if static_requested else None
    settings = extract_apn_settings(payload)
    if static_requested:
        if settings is None or settings.static is None:
            return "В найденных статьях Мотива нет подтверждённого APN для статического IP."
        return (
            f"Для подключённой услуги «Публичный статический IP-адрес» укажите APN {settings.static}. "
            f"Обычный APN для мобильного интернета — {settings.standard}."
            f"\n\nИсточник — статья Мотива «{settings.article}»."
        )
    if settings is None:
        return None
    return (
        f"Для обычного мобильного интернета Мотива укажите {settings.standard} в поле APN. "
        "Проверьте, что выбрана SIM Мотив и включены мобильные данные. "
        "Сохраните настройку и выключите и снова включите мобильные данные."
        f"\n\nИсточник настройки APN — статья Мотива «{settings.article}»."
    )


async def apn_help_reply(question: str, token: str, stand: Callable[..., Awaitable[dict]]) -> str:
    return await apn_answer(question, token, stand) or APN
