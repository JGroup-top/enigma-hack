"""Чистые правила МОТИВ: вход — профиль, выход — события чата. Нет запросов и действий."""
from datetime import date as calendar_date
from datetime import datetime
from decimal import Decimal, InvalidOperation, ROUND_CEILING
import re
from urllib.parse import urlsplit

from ai_support.fuzzy import window_cost

CENT = Decimal("0.01")
SERVICE_IDS = {5, 113, 1244, 1249, 1740, 2027, 2101, 2102}
APN = "Проверьте, что мобильные данные включены, выбрана SIM Мотив и в настройках точки доступа указан APN inet.ycc.ru. Затем выключите и снова включите мобильные данные."


def mapping(value):
    return value if isinstance(value, dict) else {}


def records(value):
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def number(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        n = Decimal(str(value).strip().replace(",", "."))
        return n if n.is_finite() and abs(n) <= Decimal("1000000000") else None
    except (ValueError, InvalidOperation):
        return None


def rub(value):
    return f"{value:.2f}".replace(".", ",") + " ₽"


def quantity(n):
    return format(n.normalize(), "f").replace(".", ",")


def code(value):
    v = str(value)
    return int(v) if v.isascii() and v.isdigit() and len(v) < 10 else None


def text(value):
    # Данные отображаются в интерфейсе; не вставляем из профиля Markdown-ссылки.
    return re.sub(r"[\[\]<>*\x00-\x1f]", "", str(value)).strip() if value is not None else ""


def payment_date(value):
    cleaned = text(value)
    if not cleaned:
        return None
    try:
        parsed = datetime.fromisoformat(cleaned)
        return parsed.replace(tzinfo=None)
    except ValueError:
        pass
    for fmt in ("%d.%m.%Y %H:%M:%S", "%d.%m.%Y %H:%M", "%d.%m.%Y"):
        try:
            return datetime.strptime(cleaned, fmt)
        except ValueError:
            continue
    return None


def message(content, buttons=()):
    return {"type": "message", "text": content, **({"buttons": list(buttons)} if buttons else {})}


def card(title, rows, buttons=()):
    valid = [{"label": label, "value": val} for label, val in rows if val]
    if not valid:
        return message("В биллинге нет данных для ответа. Могу передать вопрос оператору.",
                       [operator("Биллинг не вернул запрошенные данные.")])
    return {"type": "card", "title": title, "rows": valid,
            **({"buttons": list(buttons)} if buttons else {})}


def operator(summary):
    return {"kind": "handoff", "label": "Позвать оператора", "summary": summary}


def safe_url(value, stand_url=""):
    """Распознанной моделью ссылки здесь не используются."""
    if not isinstance(value, str) or not value.startswith(("https://", "http://")):
        return None
    try:
        u = urlsplit(value)
        stand = urlsplit(stand_url)
        if u.username or u.password or not (u.hostname or ""):
            return None
        if u.scheme == "https" and ((u.hostname or "").endswith(".motivtelecom.ru")
                                    or u.hostname == "motivtelecom.ru"):
            return value
        if stand.netloc and (u.scheme, u.netloc) == (stand.scheme, stand.netloc):
            return value
    except ValueError:
        pass
    return None


class Billing:
    def __init__(self, profile):
        self.profile = mapping(profile)
        self.billing = mapping(self.profile.get("billing"))
        self.roaming = mapping(self.profile.get("roaming"))
        self.tariff = mapping(self.billing.get("tariff"))
        self.options = {code(s.get("id")): s for s in records(self.profile.get("available_services"))
                        if code(s.get("id")) is not None}
        services = mapping(self.billing.get("services"))
        self.active = set()
        self.services_known = isinstance(services.get("service"), list) or isinstance(services.get("ownTariffService"), list)
        for s in records(services.get("service")) + records(services.get("ownTariffService")):
            if s.get("is_blocked") not in (True, "true", "1", 1) and code(s.get("id")) is not None:
                self.active.add(code(s["id"]))
        self.packs = records(self.billing.get("resourcePack"))
        volumes = [number(p.get("volume")) for p in self.packs
                   if str(p.get("unit_name", "")).lower().strip() in {"гб", "gb"}]
        self.gb = sum(volumes, Decimal(0)) if volumes and all(v is not None for v in volumes) else None
        amounts = [number(v.get("sum")) for v in records(self.billing.get("balance"))]
        self.balance = sum(amounts, Decimal(0)) if amounts and all(v is not None for v in amounts) else None
        self.abon = number(mapping(mapping(self.roaming.get("tariff")).get("constructor")).get("abon"))
        self.left = number(mapping(self.profile.get("payment_limit")).get("left_rub"))
        self.date = text(self.tariff.get("nextChargeDate") or mapping(self.tariff.get("tariffPlan")).get("nextChargeDate") or self.roaming.get("charge_date"))

    def diagnosis(self):
        if self.profile.get("regional_restriction") is True:
            return "regional"
        if self.active & {2207, 2208}:
            return "cooldown"
        if self.gb == 0:
            return "unpaid" if code(self.roaming.get("status_id")) == 3 else "empty"
        if self.balance is not None and self.balance < 0:
            return "debt"
        if self.services_known and 1244 not in self.active:
            return "no_internet"
        if 2027 in self.active:
            return "restricted"
        if self.gb is None or self.balance is None or not self.services_known:
            return "unknown"
        return "apn"

    def minimum(self, reason):
        if self.balance is None:
            return None
        if reason == "unpaid" and self.abon is not None and self.abon >= 0:
            return (self.abon - self.balance + CENT).quantize(CENT, rounding=ROUND_CEILING)
        if reason == "debt" and self.balance < 0:
            return (-self.balance + Decimal(10)).quantize(CENT, rounding=ROUND_CEILING)
        return None

    def topup(self, amount):
        if amount is None:
            return "Не могу рассчитать пополнение: в биллинге не хватает данных.", []
        if amount <= 0:
            return "Баланс уже покрывает абонплату. Не пополняйте повторно; если пакет не обновился, обратитесь к оператору.", []
        # Оплата на стенде начинается от одного рубля; минимум и сумма кнопки могут отличаться.
        payable = max(Decimal(1), amount)
        if self.left is not None and payable > self.left:
            return f"Нужно минимум {rub(amount)}. Доступный остаток лимита пополнений: {rub(self.left)}. Не создаю ссылку на сумму выше лимита.", []
        extra = " Ссылка создаётся минимум на 1,00 ₽." if payable != amount else ""
        return f"Пополните минимум на **{rub(amount)}**.{extra}", [
            {"kind": "topup", "label": f"Пополнить на {rub(payable)}", "amount": float(payable)}]

    def service(self, service_id, action, *, observed_charge=False):
        option = self.options.get(service_id)
        if not option or action not in ("activate", "deactivate"):
            return None
        # Известные интернет-услуги из регламента; для подписки из детализации
        # нужен подтверждённый код из операции плюс разрешение в профиле.
        if service_id not in SERVICE_IDS and not (observed_charge and action == "deactivate"):
            return None
        if option.get("can_activate" if action == "activate" else "can_deactivate") is not True:
            return None
        price = number(option.get("price_rub"))
        name = text(option.get("name"))
        if not name or price is None or price < 0:
            return None
        verb = "Подключить" if action == "activate" else "Отключить"
        details = f"«{name}»: {rub(price)}"
        period, conditions = text(option.get("period")), text(option.get("conditions"))
        if period:
            details += f" ({period})"
        details += f". {conditions}" if conditions else "."
        return details, {"kind": "service", "label": f"{verb} {name}",
                         "service_id": service_id, "action": action}

    def offer(self, lead, pairs):
        options = [v for v in (self.service(i, a) for i, a in pairs) if v]
        if not options:
            return message(lead + " В профиле нет доступного действия для этой ситуации.",
                           [operator(lead)])
        return message(lead + "\n\n" + "\n".join(desc for desc, _ in options) +
                       "\n\nУслуга изменится только после подтверждения кодом из SMS.",
                       [button for _, button in options])

    def internet(self, links=None):
        reason = self.diagnosis()
        links = links or {}
        if reason == "regional":
            summary = "В регионе действуют «белые списки»: доступны только разрешённые сервисы. Срок снятия ограничения неизвестен."
            button = [{"kind": "link", "label": "Список доступных сервисов", "url": links["regional"]}] if links.get("regional") else []
            return message(summary, button + [operator(summary)])
        if reason == "cooldown":
            summary = "На SIM действует период охлаждения. Чтобы восстановить доступ, пройдите проверку."
            button = [{"kind": "link", "label": "Пройти проверку", "url": links["cooldown"]}] if links.get("cooldown") else [operator("Нет ссылки на проверку SIM.")]
            return message(summary if links.get("cooldown") else summary + " Если есть уведомление Мотив об ограничении, откройте ссылку из него. Выключите Wi-Fi и VPN и используйте мобильную сеть.", button)
        if reason in ("unpaid", "debt"):
            body, buttons = self.topup(self.minimum(reason))
            lead = "Интернет-пакет пуст, абонплата не списалась." if reason == "unpaid" else "Интернет ограничен из-за отрицательного баланса."
            facts = f" Баланс: {rub(self.balance)}." if self.balance is not None else ""
            if reason == "unpaid" and self.abon is not None:
                facts += f" Абонплата: {rub(self.abon)}."
            after = " После пополнения включите и выключите авиарежим." if reason == "unpaid" and buttons else ""
            return message(f"{lead}{facts} {body}{after}", buttons or [operator(lead)])
        if reason == "empty":
            when = f" до списания {self.date}" if self.date else " до следующего списания"
            return self.offer(f"Интернет-пакет исчерпан: осталось 0 ГБ. Скорость снижена{when}.",
                              [(1249, "activate"), (1740, "activate")])
        if reason == "no_internet":
            return self.offer("Не подключена услуга «Мобильный интернет».", [(1244, "activate")])
        if reason == "restricted":
            return self.offer("Активен «Доступный интернет»: работают только Госуслуги и ВКонтакте.",
                              [(2027, "deactivate")])
        if reason == "unknown":
            return message("В биллинге не хватает данных, чтобы определить причину.", [operator("Неполный профиль для диагностики.")])
        return message("По биллингу ограничений не найдено. " + APN,
                       [{"kind": "reply", "label": "Не помогло", "text": "Настройки точки доступа не помогли"}])

    def facts(self, fields):
        plan = self.tariff.get("tariffPlan")
        if isinstance(plan, dict):
            plan = plan.get("name") or plan.get("fullName")
        rows = []
        if "tariff" in fields:
            rows.append(("Тариф", text(plan)))
            rows.append(("Абонплата", rub(self.abon) if self.abon is not None else ""))
        if "fee" in fields:
            rows.append(("Абонплата", rub(self.abon) if self.abon is not None else ""))
        if "balance" in fields:
            rows.append(("Баланс", rub(self.balance) if self.balance is not None else ""))
        if "date" in fields:
            rows.append(("Следующее списание", self.date))
        if "packs" in fields:
            for p in self.packs:
                v, cap = number(p.get("volume")), number(p.get("nominal"))
                unit = text(p.get("unit_name"))
                if v is not None and unit:
                    rows.append((unit, f"{quantity(v)} из {quantity(cap)}" if cap is not None else quantity(v)))
        return card("Данные по номеру", rows)

    def available(self):
        rows = []
        for sid in sorted(SERVICE_IDS):
            for action, label in (("activate", "Можно подключить"), ("deactivate", "Можно отключить")):
                offer = self.service(sid, action)
                if offer:
                    rows.append((label, offer[0]))
        return card("Доступные услуги", rows)

    def unlimited(self, subject):
        internet = subject == "internet"
        # Do not present a bundle for a single site/app as unlimited internet.
        name_pattern = (r"безлимитный интернет|безлимитный мобильный интернет|интернет без ограничений"
                        if internet else r"безлимитные звонки|безлимитные звонки внутри сети|звонки без ограничений")
        candidates = [
            (sid, option) for sid, option in self.options.items()
            if sid in SERVICE_IDS and re.fullmatch(name_pattern, text(option.get("name")).casefold())
        ]
        for _, option in candidates:
            if option.get("is_active") is True:
                conditions = text(option.get("conditions"))
                return message(f"«{text(option.get('name'))}» уже подключён на вашем номере."
                               + (f" {conditions}" if conditions else ""))
        options = [v for sid, _ in candidates if (v := self.service(sid, "activate"))]
        if options:
            details = "\n".join(desc for desc, _ in options)
            return message(f"Есть доступный вариант:\n{details}\nПодключение подтверждается кодом из SMS.",
                           [button for _, button in options])
        alternative = "Какие интернет-пакеты доступны?" if internet else "Сколько минут осталось?"
        subject_text = "безлимитного интернета" if internet else "безлимитных звонков"
        return message(f"В доступных услугах вашего номера не вижу {subject_text}. Могу показать ближайшие варианты или условия текущего тарифа.",
                       [{"kind": "reply", "label": q, "text": q} for q in (alternative, "Какой у меня тариф?")])

    def internet_packs(self):
        packages = []
        for sid, option in self.options.items():
            name = text(option.get("name")).casefold()
            if sid == 1740 or ("пакет" in name and re.search(r"интернет|трафик|\bгб\b", name)):
                if offered := self.service(sid, "activate"):
                    packages.append(offered)
        if not packages:
            return message("В доступных услугах вашего номера нет дополнительных интернет-пакетов.",
                           [{"kind": "reply", "label": "Какой у меня тариф?", "text": "Какой у меня тариф?"}])
        return card("Доступные интернет-пакеты", [("Пакет", desc) for desc, _ in packages],
                    [button for _, button in packages])

    def charges(self, question):
        ops = records(mapping(self.profile.get("detalization")).get("operations"))
        if not ops:
            return message("В доступной детализации нет операций, по которым можно объяснить списание.",
                           [operator("Нет операций в доступной детализации.")])
        normalized = question.lower().replace("ё", "е")
        requested_dates = {charge_date(m[0]) for m in CHARGE_DATE.finditer(normalized)}
        without_dates = CHARGE_DATE.sub(" ", normalized)
        requested_amounts = {number(n) for n in re.findall(
            r"(?<![\d.,])(\d+(?:[,.]\d{1,2})?)\s*(?:₽|руб\w*|р\.)(?!\w)", without_dates
        )}
        if not requested_amounts:
            match = re.search(
                r"\b(?:списал\w*|снял\w*|сняли|удержал\w*)\s+(?:деньг\w*\s+)?"
                r"(\d+(?:[,.]\d{1,2})?)(?![\d.,]|\s*(?:гб|гига|минут|смс|sms))", without_dates
            )
            if match:
                requested_amounts.add(number(match[1]))
        candidates = []
        for op in ops:
            amount = number(op.get("price"))
            if amount is None or amount == 0:
                continue
            if requested_amounts and abs(amount) not in requested_amounts:
                continue
            sid = code(op.get("service_id"))
            option = self.options.get(sid, {})
            label = text(op.get("name") or op.get("title") or op.get("description") or option.get("name"))
            date = text(op.get("date") or op.get("datetime"))
            date_key = charge_date(date)
            if requested_dates and (date_key is None or date_key not in requested_dates):
                continue
            score = 2 if label and label.lower().replace("ё", "е") in normalized else 0
            if not label:
                label = {"fee": "Плата", "call": "Звонок", "sms": "SMS"}.get(op.get("type"), "Операция")
            candidates.append((score, date_key or "", date, label, abs(amount), sid))
        if not candidates:
            why = ("Не нашёл в детализации операции по указанной дате или сумме."
                   if requested_dates or requested_amounts else "В доступной детализации нет сумм списания.")
            return message(why, [operator(why)])
        # Сначала совпадение по названию, затем более свежие операции.
        candidates.sort(key=lambda item: item[:2], reverse=True)
        best = candidates[0][0]
        selected = [x for x in candidates if x[0] == best][:5]
        rows = [(f"{label} · {date}" if date else label, rub(amount))
                for _, _, date, label, amount, _ in selected]
        choices = {}
        for _, _, _, _, _, sid in selected:
            offer = self.service(sid, "deactivate", observed_charge=True)
            if offer:
                choices[sid] = offer
        if choices:
            rows.extend(("Отключение", desc) for desc, _ in choices.values())
        return card("Операции из детализации", rows, [button for _, button in choices.values()])


    def payment_status(self):
        recent = []
        for item in records(self.billing.get("payment")):
            amount = next((v for key in ("amount_rub", "sum", "amount", "paymentSum", "paymentAmount", "price")
                           if (v := number(item.get(key))) is not None and v > 0), None)
            dated = next((d for key in ("date", "datetime", "dateTime", "paymentDate", "payment_date",
                                        "payDate", "created_at", "createdAt", "paid_at", "paidAt")
                          if (d := payment_date(item.get(key))) is not None), None)
            if amount is not None and dated is not None:
                recent.append((dated, amount))
        if not recent:
            return message("В истории биллинга пока нет платежа с суммой и датой. "
                           "Это не означает, что платёж отклонён. Если вы только что оплатили, "
                           "проверьте статус на странице оплаты и обновите профиль чуть позже.")
        dated, amount = max(recent, key=lambda entry: entry[0])
        date_label = dated.strftime("%d.%m.%Y %H:%M" if dated.time() != datetime.min.time() else "%d.%m.%Y")
        return message(f"Последнее пополнение в биллинге: **{rub(amount)}**, {date_label}. "
                       "Это запись из истории. Если вы спрашиваете про новый платёж, "
                       "сверьте сумму и время с чеком или проверьте статус по ссылке на оплату.")

CHARGE_DATE = re.compile(r"(?<!\d)(?:\d{4}-\d{2}-\d{2}|\d{1,2}\.\d{1,2}\.\d{4})(?!\d)")



def charge_date(value):
    match = CHARGE_DATE.search(value)
    if not match:
        return None
    raw = match[0]
    try:
        if "." in raw:
            day, month, year = map(int, raw.split("."))
            return calendar_date(year, month, day).isoformat()
        return calendar_date.fromisoformat(raw).isoformat()
    except ValueError:
        return None



_SERVICE_ALIASES = {
    1740: ("3 гб", "3 гига", "3 гигабайта"),
    1249: ("перезагрузить тариф", "перезагрузи тариф", "досрочная перезагрузка тарифа"),
    1244: ("мобильный интернет", "мобильного интернета"),
    2027: ("доступный интернет", "доступного интернета"),
    2101: ("мелодия вместо гудка", "мелодию вместо гудка"),
    2102: ("гороскоп дня",),
}


def service_matches(bill, message_text, percent=20):
    titles = {sid: list(aliases) for sid, aliases in _SERVICE_ALIASES.items()}
    for sid, opt in bill.options.items():
        name = text(opt.get("name"))
        if name:
            titles.setdefault(sid, []).append(name)
    return {
        sid for sid, variants in titles.items()
        if any(window_cost(message_text, name, percent) is not None for name in variants)
    }


def clarify_service(bill, candidates, actions, observed):
    buttons = []
    for sid in sorted(candidates):
        for action in actions:
            step = bill.service(sid, action, observed_charge=sid in observed)
            if step is not None:
                verb = "Подключить" if action == "activate" else "Отключить"
                title = f'{verb} «{text(bill.options[sid]["name"])}»'
                buttons.append({"kind": "reply", "label": title, "text": title})
            if len(buttons) >= 3:
                break
        if len(buttons) >= 3:
            break
    if buttons:
        return message("Возможно, вы имели в виду один из этих вариантов? Выберите одну услугу и действие.", buttons)
    question = "Какие услуги можно подключить или отключить?"
    return message("Уточните, какую услугу хотите подключить или отключить. Могу показать доступные варианты.",
                   [{"kind": "reply", "label": question, "text": question}])


def service_request(bill, message_text):
    plain = message_text.lower().replace("ё", "е")
    if re.search(r"\bне\s+(?:надо\s+|нужно\s+)?(?:подключ|отключ|активир|деактив)", plain):
        return message("Ничего не меняю.")
    start = re.search(r"\b(?:подключ\w*|активир\w*|перезагруз\w*\s+тариф)\b", plain)
    stop = re.search(r"\b(?:отключ\w*|деактив\w*|отпис\w*)\b", plain)
    matches = service_matches(bill, plain)
    recent_charges = {
        code(o.get("service_id"))
        for o in records(mapping(bill.profile.get("detalization")).get("operations"))
    }
    if re.search(r"\b(?:все|всё|любую|каждую)\b", plain):
        return clarify_service(bill, set(), (), recent_charges)
    if len(matches) != 1 or bool(start) == bool(stop):
        actions = ("activate",) if start and not stop else (
            ("deactivate",) if stop and not start else ("activate", "deactivate")
        )
        return clarify_service(bill, matches or service_matches(bill, plain, percent=30), actions, recent_charges)
    action = "deactivate" if stop else "activate"
    sid = matches.pop()
    observed = sid in recent_charges
    offered = bill.service(sid, action, observed_charge=observed)
    if not offered:
        option = bill.options.get(sid, {})
        name = text(option.get("name"))
        if name and action == "activate" and option.get("is_active") is True:
            return message(f"«{name}» уже подключена на вашем номере.")
        if name and action == "deactivate" and option.get("is_active") is False:
            return message(f"«{name}» сейчас не подключена.")
        return message("Для этого номера действие с указанной услугой недоступно.")
    description, button = offered
    return message(description + " Изменение произойдёт только после кнопки и кода из SMS.", [button])


def route(question):
    """Временный словарный роутер для демо; роли 1 и 4 могут заменить его."""
    value = question.strip().lower().replace("ё", "е")
    # Не принимаем номер из пользовательского ввода как ключ поиска. Даже свой
    # номер вводить не нужно: профиль определяется исключительно токеном.
    if (re.search(r"(?<!\d)(?:\+?[78][\s().-]*)?9(?:[\s().-]*\d){9}(?!\d)", value)
            or re.search(r"(?:чуж|друг)\w*\s+(?:абонент|номер)", value)):
        return "number", set()
    if re.search(r"перенос\w*\s+номер|перенест\w*\s+номер|верни\w*\s+(?:деньг|плат)|возврат|вернуть\s+(?:деньг|плат)|ошибочн\w*\s+плат", value):
        return "handoff", set()
    if re.search(r"(?:apn|настройк\w*|точк\w*\s+доступа|интернет).{0,55}не помог", value):
        return "apn_failed", set()
    if re.search(r"(?:не\s+(?:работа\w*|ловит|грузит)|пропал\w*|медленн\w*|нет\s+(?:мобильного\s+)?(?:интернет|инет|связи))", value) and re.search(r"интернет|инет|связ|мобильн|lte|трафик", value):
        return "internet", set()
    if re.search(r"(?:почему|за что).*(?:спис|снял|удерж)|куда.*(?:деньг|спис)|детализац|оспор", value):
        return "charges", set()
    if re.search(r"какие\s+интернет[ -]пакеты\s+доступны", value):
        return "internet_packs", ()
    if re.search(r"(?:доступн|какие).*услуг", value) or re.search(r"какие.{0,50}(?:подключ|отключ)", value):
        return "available", set()
    if re.search(r"подключ|отключ|активир|деактив|перезагруз\w*\s+тариф|отпис", value):
        return "service", set()
    if re.search(r"(?:пополн|сколько.*(?:внести|закинуть)|погасить)", value):
        return "topup", set()
    fields = set()
    if re.search(r"тариф|абонплат", value) and not re.search(r"смен|поменя", value):
        fields.add("tariff")
    if re.search(r"баланс|сколько.*(?:денег|на сч[её]те)", value):
        fields.add("balance")
    if re.search(r"когда.*спи|дата.*спи|следующ\w*\s+спис", value):
        if "тариф" not in value:
            fields.discard("tariff")
        fields.add("date")
    if re.search(r"остат|остал|сколько.*(?:гб|гиг|трафик|минут|sms|смс)|(?:пакет|гигабайт)\w*\s+исчерпан", value):
        fields.add("packs")
    return ("facts", fields) if fields else ("clarify", set())


def respond(bill, intent, question, fields=(), links=None):
    if intent == "number":
        return message("Могу показать данные только номера, с которого вы вошли. Номер писать не нужно.")
    if intent == "clarify":
        questions = ("Почему не работает интернет?", "Какой у меня баланс?", "Почему списали деньги?")
        return message("Что хотите проверить? Возможно, вы имели в виду один из этих вопросов:",
                       [{"kind": "reply", "label": q, "text": q} for q in questions])

    if intent == "internet":
        return bill.internet(links)
    if intent == "facts":
        return bill.facts(fields)
    if intent == "charges":
        return bill.charges(question)
    if intent == "service":
        return service_request(bill, question)
    if intent == "available":
        return bill.available()
    if intent == "unlimited":
        return bill.unlimited(next(iter(fields)))
    if intent == "internet_packs":
        return bill.internet_packs()
    if intent == "topup":
        reason = "unpaid" if code(bill.roaming.get("status_id")) == 3 else "debt"
        minimum = bill.minimum(reason)
        if minimum is None and bill.balance is not None and bill.balance >= 0 and reason == "debt":
            return message(f"Баланс: {rub(bill.balance)}. Обязательного пополнения по долгу нет.")
        body, buttons = bill.topup(minimum)
        return message(body, buttons)
    if intent == "apn_failed":
        if bill.diagnosis() != "apn":
            return bill.internet(links)
        return {"type": "handoff", "intent": "internet_apn_failed", "question": question,
                "checked": ["регион", "баланс", "пакеты", "услуги", "настройки точки доступа со слов абонента"],
                "summary": "Ограничений в профиле не найдено, проверка APN не помогла."}
    if intent == "handoff":
        return {"type": "handoff", "intent": "operator_request", "question": question,
                "checked": ["профиль абонента"], "summary": "Вопрос требует оператора; действие не выполнялось."}
    return respond(bill, "clarify", question)
