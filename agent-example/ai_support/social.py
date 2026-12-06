"""Give the language model a narrow, text-only role in social replies."""
from collections.abc import Awaitable, Callable
import re

from .wording import request_verified_wording

_GREET = r"(?:привет(?:ик|ствую)?|здравствуй(?:те)?|доброе утро|добрый (?:день|вечер)|здаров(?:а|о)?|здрасте|хай)"
_OPTIONAL_GREETING = rf"(?:{_GREET}[,.! ]+)?"
_SOCIAL = (
    ("wellbeing", re.compile(rf"{_OPTIONAL_GREETING}(?:ну[, ]+)?(?:как (?:у вас |у тебя )?дела|как (?:вы|ты)|как поживаете|как жизнь|как (?:у вас |у тебя )?настроение|как сам(?:а)?)[?!. ]*")),
    ("identity", re.compile(rf"{_OPTIONAL_GREETING}(?:кто (?:ты|вы)|ты кто|вы кто|(?:ты|вы) (?:бот|робот|человек)|что (?:ты умеешь|вы умеете)|чем (?:ты можешь|вы можете) помочь)[?!. ]*")),
    ("greeting", re.compile(rf"{_GREET}[?!. ]*")),
    ("thanks", re.compile(r"(?:спасибо(?: большое| за помощь)?|спс|большое спасибо|благодарю(?: вас)?)[?!. ]*")),
    ("apology", re.compile(r"(?:извините(?: пожалуйста)?|извини|прошу прощения|простите(?: пожалуйста)?)[?!. ]*")),
    ("farewell", re.compile(r"(?:до свидания|до встречи|пока|всего доброго|хорошего дня|спасибо[, ]+до свидания)[?!. ]*")),
)

# Separate the generated sentence from the support redirect. Neither the caller's
# text nor billing data is sent to the model on this path.
_TONE = {
    "wellbeing": ("Абонент вежливо спросил, как дела или какое настроение.",
                  "Всё отлично, спасибо!",
                  r"(?:вс[её] |у меня вс[её] )?(?:хорошо|отлично|прекрасно|замечательно)(?:, спасибо(?:, что спросили)?)?[.!]"),
    "identity": ("Абонент хочет узнать, кто ему отвечает. Назови себя агентом поддержки Мотива.",
                 "Я агент поддержки Мотива.",
                 r"я (?:виртуальный |цифровой )?(?:агент|помощник|ассистент) (?:поддержки )?(?:Мотива|«Мотив»)[.!]"),
    "greeting": ("Абонент поздоровался. Вежливо поздоровайся и представься агентом поддержки Мотива.",
                 "Здравствуйте! Я агент поддержки Мотива.",
                 r"(?:Здравствуйте|Приветствую|Добрый день|Добрый вечер|Доброе утро)[!.] (?:я|Я) (?:виртуальный )?(?:агент|помощник|ассистент) (?:поддержки )?(?:Мотива|«Мотив»)[.!]"),
    "thanks": ("Абонент поблагодарил. Коротко и тепло ответь на благодарность.",
               "Пожалуйста!", r"(?:пожалуйста|всегда пожалуйста|не за что|рад помочь|рад был помочь)[.!]"),
    "apology": ("Абонент вежливо извинился. Коротко ответь, что всё в порядке.",
                "Всё в порядке!", r"(?:вс[её] в порядке|ничего страшного|не переживайте|не стоит извиняться)[.!]"),
    "farewell": ("Абонент прощается. Вежливо попрощайся.",
                 "До свидания!", r"(?:до свидания|до встречи|всего доброго|хорошего дня|всего хорошего)[.!]"),
}

REDIRECT = "Чем могу помочь с услугами Мотива?"
_FAREWELL_REDIRECT = "Если понадобится помощь с услугами Мотива, обращайтесь."


def social_topic(normalized: str) -> str | None:
    # Full match keeps e.g. «Привет, какой баланс?» on the billing path.
    return next((topic for topic, pattern in _SOCIAL if pattern.fullmatch(normalized)), None)


async def friendly_reply(topic: str, model: Callable[[list[dict]], Awaitable[str]] | None) -> str:
    situation, fallback, allowed = _TONE[topic]
    text = fallback
    if model is not None:
        wording = await request_verified_wording(
            model,
            [{"role": "system", "content": (
                "Ты агент поддержки Мотива. Напиши короткий вежливый ответ на обычную реплику. "
                "Не задавай встречных вопросов, не добавляй ссылок, эмодзи и обещаний. "
                "Ничего не говори о счёте, тарифе, услугах или действиях. Верни только текст ответа."
            )}, {"role": "user", "content": f"{situation} Пример допустимого ответа: {fallback}"}],
            re.compile(allowed, re.IGNORECASE), log_context="Social reply",
        )
        if wording is not None:
            # Shared validator adds a period; don't concatenate it with an exclamation mark.
            text = wording.removesuffix(".") if wording.endswith("!.") else wording
    if topic == "farewell":
        redirect = _FAREWELL_REDIRECT
    elif topic in {"greeting", "identity"}:
        redirect = "Чем могу помочь?"
    else:
        redirect = REDIRECT
    return f"{text} {redirect}"
