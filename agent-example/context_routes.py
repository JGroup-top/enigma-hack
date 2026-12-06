"""Normalize common typos and resolve short, read-only chat follow-ups."""
import re

from ai_support.fuzzy import correct_words, token_cost, words
from billing_rules import route

# Canonical intent words and inflections, not a catalogue of misspellings.
_INTENT_WORDS = frozenset({
    "интернет", "инет", "работает", "баланс", "трафик", "тариф", "сколько", "осталось",
    "минут", "списали", "роуминг", "турции", "прошла", "прошел", "оплатилось",
    "пополнить", "подключить", "подключите", "подключи", "подключим", "подключу",
    "отключить", "отключите", "отключи", "отключим", "отключу",
})
_COLLOQUIAL_HOW_MUCH = re.compile(r"\b(?:скока|скок)\b")
PAYMENT = re.compile(
    r"\bоплатилось\b"
    r"|\b(?:прош[еёл]\w*|зачисл\w*|поступ\w*|дош[еёл]\w*|проведен\w*|статус)\b"
    r"[^.!?]{0,40}\b(?:оплат\w*|платеж\w*|пополнен\w*)\b"
    r"|\b(?:оплат\w*|платеж\w*|пополнен\w*)\b[^.!?]{0,40}"
    r"\b(?:прош[еёл]\w*|зачисл\w*|поступ\w*|дош[еёл]\w*|проведен\w*|статус)\b"
    r"|\bпровер\w*\s+(?:мое\s+|последнее\s+)?(?:пополнен\w*|платеж\w*)\b"
)
AMBIGUOUS_MONEY = re.compile(r"(?:куда (?:у меня )?делись деньги|деньги (?:пропали|исчезли|ушли))[?!. ]*$")
INTERNET_SUBJECT = re.compile(
    r"(?:у меня |вопрос (?:про|об?) |проблема с )?(?:мобильн\w* )?(?:интернет\w*|инет|связь|связью)[?!. ]*$"
)
INTERNET_FAILURE = re.compile(r"(?:он |все еще )?(?:не работает|не пашет|не грузит|не ловит|пропал)[?!. ]*$")
APN_RETRY = re.compile(r"(?:а\s+)?(?:не помогло|все еще не работает|ничего не изменилось|не получилось)[?!. ]*$")
COST = re.compile(r"(?:а\s+)?(?:сколько(?:\s+(?:это|тогда))?(?:\s+(?:спишут|стоит|будет стоить|будет списание))?|какая сумма)[?!. ]*$")
DATE = re.compile(r"(?:а\s+)?(?:когда|какого числа)(?:\s+это)?[?!. ]*$")


def normalize(message):
    result = " ".join(message.casefold().replace("ё", "е").split())
    return correct_words(_COLLOQUIAL_HOW_MUCH.sub("сколько", result), _INTENT_WORDS)



def last_pair(history):
    if len(history) < 2:
        return "", ""
    user, assistant = history[-2:]
    if user.get("role") != "user" or assistant.get("role") != "assistant":
        return "", ""
    return (normalize(str(user.get("content") or "")[:1000]),
            str(assistant.get("content") or "")[:2000])


def followup(message, history):
    prev, reply = last_pair(history)
    if not prev or not reply:
        return None
    prior, fields = route(prev)
    if ((INTERNET_SUBJECT.fullmatch(prev) and INTERNET_FAILURE.fullmatch(message))
            or (INTERNET_FAILURE.fullmatch(prev) and INTERNET_SUBJECT.fullmatch(message))):
        return "internet", ()
    if APN_RETRY.fullmatch(message) and prior in {"internet", "clarify"} and "поле APN" in reply:
        return "apn_failed", ()
    if (APN_RETRY.fullmatch(message) and prior == "internet"
            and ("inet.ycc.ru" in reply or "настройки точки доступа" in reply)):
        return "apn_failed", ()
    if not reply.startswith("Данные по номеру\n"):
        return None
    if COST.fullmatch(message) and "date" in fields and "\nСледующее списание:" in reply:
        return "facts", ("fee",)
    if DATE.fullmatch(message) and "tariff" in fields and "\nТариф:" in reply:
        return "facts", ("date",)
    return None


_TARIFF_VERBS = ("сменить", "смени", "поменять", "поменяй", "заменить", "замени", "переключить", "переключи")
_TARIFF_NOUNS = ("тариф", "тарифа", "тарифом", "тарифный")
_PAST_TARIFF = re.compile(r"\b(?:почему|за что)\b[^.!?]{0,40}\b(?:сменили|поменяли|заменили|переключили|изменился|поменялся)\b")


def is_tariff_change(normalized: str) -> bool:
    # Typos alone are not a route: require both action and subject close together.
    for clause in re.split(r"[.!?;]", normalized):
        if _PAST_TARIFF.search(clause) or re.search(r"\bне (?:хочу|надо|нужно|меняйте|меняй)\b", clause):
            continue
        if re.search(r"\b(?:перейти на|хочу|выбрать)\s+(?:другой|новый)\s+тариф\b", clause):
            return True
        words = re.findall(r"[а-я]+", clause)
        for i, word in enumerate(words):
            if word in {"сменили", "поменяли", "заменили", "переключили"}:
                continue
            if any(token_cost(word, verb) is not None for verb in _TARIFF_VERBS) and any(
                token_cost(noun, tariff) is not None for noun in words[i+1:i+5] for tariff in _TARIFF_NOUNS
            ):
                return True
    return False


_UNLIMITED_FORMS = ("безлимит", "безлимитный", "безлимитные", "безлимитного", "безлимитных", "безлимитка")
_UNLIMITED_CANCEL = re.compile(r"\b(?:отключ\w*|убра\w*|убери|отмен\w*|не\s+(?:хочу|нуж\w*))\b")


def unlimited_request(normalized: str) -> str | None:
    if _UNLIMITED_CANCEL.search(normalized) or re.search(
        r"\bсколько\b[^.!?]{0,48}\b(?:остал\w*|доступно)\b", normalized
    ):
        return None
    if not any(token_cost(word, form, percent=30) is not None
               for word in words(normalized) for form in _UNLIMITED_FORMS):
        return None
    data = bool(re.search(r"\b(?:интернет\w*|инет|трафик\w*)\b", normalized))
    calls = bool(re.search(r"\b(?:звон\w*|минут\w*|вызов\w*)\b", normalized))
    if data != calls:
        return "internet" if data else "calls"
    return "unspecified"
