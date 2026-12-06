"""Keep a roaming follow-up on topic and show only country-specific KB evidence."""
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import re

import httpx

from billing_rules import mapping, records, text
from context_routes import normalize


ROAMING = re.compile(r"\bроуминг\w*\b", re.IGNORECASE)
COUNTRY_FOLLOWUP = re.compile(r"(?:а\s+)?(?:в|во)\s+[а-яё][а-яё -]{1,30}[?.!]*", re.IGNORECASE)


@dataclass(frozen=True)
class Destination:
    name: str
    location: str
    mentions: re.Pattern[str]


DESTINATIONS = (
    Destination("Турция", "в Турции", re.compile(r"\bтурци(?:я|и|ю|ей|е)\b", re.IGNORECASE)),
    Destination("Казахстан", "в Казахстане", re.compile(r"\bказахстан(?:а|е|у|ом)?\b", re.IGNORECASE)),
    Destination("Армения", "в Армении", re.compile(r"\bармени(?:я|и|ю|ей|е)\b", re.IGNORECASE)),
    Destination("Грузия", "в Грузии", re.compile(r"\bгрузи(?:я|и|ю|ей|е)\b", re.IGNORECASE)),
)


def destination_from_message(message: str) -> Destination | None:
    matches = [destination for destination in DESTINATIONS if destination.mentions.search(message)]
    return matches[0] if len(matches) == 1 else None


def is_roaming_question(message: str, history: list[dict], local_intent: str) -> bool:
    if local_intent not in {"clarify", "facts", "internet"}:
        return False
    if ROAMING.search(message):
        return True
    if not COUNTRY_FOLLOWUP.fullmatch(message.strip()) or destination_from_message(message) is None:
        return False
    for turn in reversed(history):
        if turn.get("role") == "user":
            content = turn.get("content")
            return isinstance(content, str) and bool(ROAMING.search(normalize(content[:1000])))
    return False


def country_excerpt(payload: dict, destination: Destination) -> str | None:
    for result in records(mapping(payload).get("results")):
        if not ROAMING.search(f"{text(result.get('title'))} {text(result.get('section'))}"):
            continue
        sentences = re.split(r"(?<=[.!?])\s+|\n+", str(result.get("text") or ""))
        for sentence in sentences:
            excerpt = text(sentence)
            if 0 < len(excerpt) <= 400 and destination.mentions.search(excerpt):
                return excerpt
    return None


async def roaming_answer(question: str, token: str, stand: Callable[..., Awaitable[dict]]) -> str:
    destination = destination_from_message(question)
    if destination is None:
        return "Вы спрашиваете о роуминге. Для какой страны нужны условия связи?"

    subject = f"Вы спрашиваете о роуминге {destination.location}."
    try:
        data = await stand("GET", "/kb/search", token, params={"q": f"роуминг {destination.name}", "limit": 5})
    except (httpx.HTTPError, ValueError, TypeError):
        return f"{subject} Сейчас не удалось проверить условия в базе знаний."
    excerpt = country_excerpt(data, destination)
    if excerpt:
        return f"{subject} В базе знаний Мотива указано: {excerpt}"
    return f"{subject} В найденных статьях Мотива нет подтверждённых условий для этой страны."
