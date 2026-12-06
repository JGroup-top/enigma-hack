"""Normalize common typos and resolve short, read-only chat follow-ups."""
import re

from billing_rules import route

TYPOS = (
    (r"\b(?:подклю[сш]|подклч|подкюч|подлюч)(?=(?:ить|ите|им|и|у)\b)", "подключ"),
    (r"\b(?:отклю[сш]|отклч|откюч|отлюч)(?=(?:ить|ите|им|и|у)\b)", "отключ"),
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


_TARIFF_VERBS = ("сменить", "смени", "поменять", "поменяй", "заменить", "замени", "переключить", "переключи")
_TARIFF_NOUNS = ("тариф", "тарифа", "тарифом", "тарифный")
_PAST_TARIFF = re.compile(r"\b(?:почему|за что)\b[^.!?]{0,40}\b(?:сменили|поменяли|заменили|переключили|изменился|поменялся)\b")


def _one_edit(a: str, b: str) -> bool:
    if a == b:
        return True
    if len(a) > len(b):
        a, b = b, a
    if len(b) - len(a) > 1:
        return False
    if len(a) != len(b):
        return any(b[:i] + b[i + 1:] == a for i in range(len(b)))
    different = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    return len(different) == 1 or (
        len(different) == 2 and different[1] == different[0] + 1
        and a[different[0]] == b[different[1]] and a[different[1]] == b[different[0]]
    )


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
            if any(_one_edit(word, verb) for verb in _TARIFF_VERBS) and any(
                _one_edit(noun, tariff) for noun in words[i+1:i+5] for tariff in _TARIFF_NOUNS
            ):
                return True
    return False
