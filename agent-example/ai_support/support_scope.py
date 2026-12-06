"""Handle clear out-of-scope requests without exposing billing to the language model."""
import asyncio
from collections.abc import Awaitable, Callable
import logging
import re
from typing import Literal


logger = logging.getLogger("uvicorn.error")
OUTSIDE_TOPIC = re.compile(
    r"\b(?:посоветуй\w*|порекомендуй\w*|подскажи\w*|выбери\w*)\s+(?:мне\s+)?"
    r"(?:(?:хороший|интересный|новый)\s+)?(?:фильм\w*|сериал\w*|книг\w*|рецепт\w*)\b"
    r"|\b(?:какая|скажи\w*|подскажи\w*|будет ли)\b[^.!?]{0,40}\bпогод\w*\b"
    r"|^\s*погод\w*\b"
    r"|\bкто\s+(?:написал|снял|сыграл)\b"
    r"|\bрасскажи\w*\s+(?:анекдот\w*|шутк\w*)\b"
    r"|\bкак\s+приготовить\b",
    re.IGNORECASE,
)
SUPPORT_HINT = re.compile(
    r"\b(?:мотив\w*|сим\w*|sim\w*|интернет\w*|инет\w*|связ\w*|сеть|сет[ьи]|"
    r"роуминг\w*|тариф\w*|баланс\w*|абон\w*|списан\w*|услуг\w*|плат[её]ж\w*|"
    r"сч[её]т\w*|оператор\w*|номер\w*|телефон\w*|офис\w*|договор\w*|пакет\w*|трафик\w*|смс|sms)\b",
    re.IGNORECASE,
)

DEFAULT_REPLY = "Я помогаю с услугами Мотива. Могу подсказать по тарифу, связи или списаниям."
TOPIC = (
    r"(?:тариф(?:ам|ами|ах|у|ом|е|ов|ы)?|связ(?:и|ью|ь)|списани(?:ям|ями|ях|ю|ем|и|я)|"
    r"баланс(?:у|ом|е)?|(?:мобильн(?:ому|ым|ом) )?интернет(?:у|ом|е)?|услуг(?:ам|ами|ах|и)?)"
)
SCOPE_REPLY = re.compile(
    r"(?:я |этот чат )?(?:помогаю|помогает|могу помочь) (?:с|по) "
    r"(?:(?:вопросам|вопросами) (?:по|об?|с) )?(?:услугами|услугам|услугах) "
    r"(?:оператора )?(?:Мотив[ауе]?|«Мотив»)\."
    rf"(?: +(?:(?:я )?могу (?:подсказать|помочь|ответить)|задайте вопрос|можете задать вопрос) "
    rf"(?:вам )?(?:(?:с|по|о) )?(?:вопросам? (?:по|об?|с) )?{TOPIC}"
    rf"(?:(?:, | (?:или|и) ){TOPIC}){{0,4}}\.)?",
    re.IGNORECASE,
)


def detect_support_scope(message: str, local_intent: str) -> Literal["support", "mixed", "off_topic"]:
    if not OUTSIDE_TOPIC.search(message):
        return "support"
    if local_intent != "clarify":
        return "mixed"
    return "support" if SUPPORT_HINT.search(message) else "off_topic"


async def off_topic_reply(call_model: Callable[[list[dict]], Awaitable[str]] | None) -> str:
    if call_model is None:
        return DEFAULT_REPLY
    prompt = [
        {"role": "system", "content": "Ты помощник мобильного оператора Мотив."},
        {"role": "user", "content": (
            "Запрос абонента не относится к услугам оператора. Напиши короткий ответ: "
            "скажи, что помогаешь с услугами Мотива, и предложи помощь с тарифом, связью или списаниями. "
            "Верни только одно или два предложения без приветствия, ссылок, кнопок и советов вне темы. "
            f"Пример: {DEFAULT_REPLY}"
        )},
    ]
    try:
        answer = await asyncio.wait_for(call_model(prompt), timeout=3)
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError, ImportError) as error:
        logger.info("Support scope: fallback after model error (%s)", type(error).__name__)
        return DEFAULT_REPLY
    if isinstance(answer, str) and SCOPE_REPLY.fullmatch(answer.strip()):
        logger.info("Support scope: verified off-topic reply")
        return answer.strip()
    logger.info("Support scope: fallback after response validation")
    return DEFAULT_REPLY
