"""Normalize common typos and resolve short, read-only chat follow-ups."""
import re

from billing_rules import route

TYPOS = (
    (r"\b(?:интирнет|интернт|интерент|интеренет|интырнет|интерет|интрнет|интрэнет|инэт)\b", "интернет"),
    (r"\b(?:роботает|работаит|работет|рабтает|работаает|рабатает)\b", "работает"),
    (r"\b(?:баланас|балоанс|баланc|боланс|бланс|балнс)\b", "баланс"),
    (r"\b(?:трофик|трафек)\b", "трафик"),
    (r"\b(?:тарив|тарифв|тарифф)\b", "тариф"),
    (r"\b(?:скока|скок|сколька|сколко)\b", "сколько"),
    (r"\b(?:осталос|осталосьь|асталось)\b", "осталось"),
    (r"\b(?:минт|менут|минуд)\b", "минут"),
    (r"\b(?:спесали|списалиь|списле|списалися)\b", "списали"),
    (r"\b(?:роуменг|роумнг|роуменг|рауминг)\b", "роуминг"),
    (r"\b(?:турцыи|турцый|турцйи|турци)\b", "турции"),
    (r"\b(?:праша|прошл|проша)\s+(ли\s+)?(оплата|платеж)\b", r"прошла \1\2"),
)
PAYMENT = re.compile(
    r"\bоплатил(?:ось|ост|ос)\b"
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
    for bad, good in TYPOS:
        result = re.sub(bad, good, result)
    return result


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


_GREET = r"(?:привет(?:ик|ствую)?|здравствуй(?:те)?|доброе утро|добрый (?:день|вечер)|здаров(?:а|о)?|здрасте|хай)"
_SOCIAL = (
    (re.compile(rf"(?:{_GREET}[,.! ]+)?(?:как (?:у вас |у тебя )?дела|как (?:вы|ты)|как поживаете|как жизнь)[?!. ]*"),
     "Всё отлично, спасибо! Чем могу помочь с услугами Мотива?"),
    (re.compile(rf"(?:{_GREET}[,.! ]+)?(?:кто (?:ты|вы)|ты кто|вы кто|ты бот|вы бот)[?!. ]*"),
     "Я агент поддержки Мотива. Чем помочь: с тарифом, связью, балансом или списаниями?"),
    (re.compile(rf"{_GREET}[?!. ]*"),
     "Здравствуйте! Я агент поддержки Мотива. Чем могу помочь?"),
    (re.compile(r"(?:спасибо(?: большое)?|большое спасибо|благодарю(?: вас)?)[?!. ]*"),
     "Пожалуйста! Могу ещё чем-нибудь помочь по услугам Мотива?"),
)


def social_reply(normalized):
    # Only complete social messages. A greeting plus a real request still routes normally.
    return next((reply for pattern, reply in _SOCIAL if pattern.fullmatch(normalized)), None)
