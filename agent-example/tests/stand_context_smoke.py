"""Opt-in real stand regression. Only login, profile and knowledge-base calls."""
import asyncio
from collections import Counter
import json
import math
import os
from decimal import Decimal
from time import perf_counter

import httpx
import uvicorn

import main

NS = tuple(range(1, 12))
CENT = Decimal("0.01")
INTERNET = (
    "Регион, интырнет не роботает!!!",
    "почему не рабтает интерент?",
    "Здравствуйте! почиму не роботает интирнет???",
    "весь день интернт не работает...",
    "не работаает инэт",
    "извените интернет вообще не ловит",
    "интеренет опять не роботает",
    "связь есть, интерет не работет?",
    "пачиму интирнет не работает",
    "что не так? инэт не роботает уже час",
)


def D(value):
    return Decimal(str(value).replace(",", "."))


def rub(value):
    return f"{value:.2f} ₽".replace(".", ",")


def profile_reason(p):
    b = p["billing"]
    balance = sum((D(x["sum"]) for x in b["balance"]), Decimal(0))
    fee = D(p["roaming"]["tariff"]["constructor"]["abon"])
    active = {int(x["id"]) for seq in ("service", "ownTariffService")
              for x in b["services"].get(seq, []) if x.get("is_blocked") not in {True, 1, "true", "1"}}
    gb = sum(D(x["volume"]) for x in b["resourcePack"] if x["unit_name"].casefold() == "гб")
    keys = ((bool(p.get("regional_restriction")), "белые списки"),
            (bool(active & {2207, 2208}), "охлаждения"),
            (gb == 0 and str(p["roaming"].get("status_id")) == "3", "абонплата не списалась"),
            (gb == 0, "пакет исчерпан"),
            (balance < 0, "отрицательного баланса"),
            (1244 not in active, "не подключена"),
            (2027 in active, "доступный интернет"))
    reason = next((name for flag, name in keys if flag), "ограничений не найдено")
    minimum = (fee - balance + CENT) if reason == "абонплата не списалась" else (
        -balance + Decimal(10) if reason == "отрицательного баланса" else None)
    return reason, balance, fee, minimum


def shown(event):
    return str(event.get("text") or "") or "\n".join(
        [event.get("title", "")] + [f'{r["label"]}: {r["value"]}' for r in event.get("rows", [])])


def history(query, event):
    return [{"role": "user", "content": query}, {"role": "assistant", "content": shown(event)}]


async def run():
    real_stand = main.stand
    requests = Counter()
    seen = []
    ban = []
    blocked = []

    async def read_only(method, path, token, **kwargs):
        requests[(method, path)] += 1
        if (method, path) not in {("GET", "/profile"), ("GET", "/kb/search")}:
            ban.append((method, path))
            raise AssertionError("Action barred in read-only QA")
        return await real_stand(method, path, token, **kwargs)

    main.stand = read_only
    cfg = uvicorn.Config(main.app, host="127.0.0.1", port=8666, log_level="critical", access_log=False)
    server = uvicorn.Server(cfg)
    task = asyncio.create_task(server.serve())
    try:
        for _ in range(100):
            if server.started:
                break
            await asyncio.sleep(.03)
        assert server.started

        auth = (os.environ["CLIENT_ID"], os.environ["CLIENT_SECRET"])
        async with (
            httpx.AsyncClient(base_url=main.STAND_URL, timeout=18) as remote,
            httpx.AsyncClient(base_url="http://127.0.0.1:8666", timeout=40) as app
        ):
            sem = asyncio.Semaphore(3)

            async def ask(tag, headers, query, predicate, prior=()):
                start = perf_counter()
                first = None
                events = []
                try:
                    async with app.stream("POST", "/chat", headers=headers,
                                          json={"message": query, "history": list(prior)}) as r:
                        async for line in r.aiter_lines():
                            if line.startswith("data: "):
                                if first is None:
                                    first = perf_counter() - start
                                events.append(json.loads(line[6:]))
                        code = r.status_code
                except httpx.HTTPError:
                    code = 0
                end = perf_counter() - start
                event = events[-1] if events else {}
                ok = bool(code == 200 and events and predicate(event, events))
                seen.append((tag, ok, first, end))
                details = shown(event)[:200] if not ok else ""
                print(f"{'PASS' if ok else 'FAIL'} {tag} [{event.get('type',code)}] {details}", flush=True)
                return event

            async def subscriber(i):
                async with sem:
                    return await track(i)

            async def track(i):
                auth_reply = await remote.post("/oauth/token", auth=auth, data={
                    "grant_type": "password", "username": str(9000000000 + i),
                    "password": os.getenv("TEST_SUBSCRIBER_PASSWORD", "motiv2026")})
                if auth_reply.status_code != 200:
                    blocked.append((i, "OAuth"))
                    print(f"BLOCKED {i:02d} OAuth {auth_reply.status_code}", flush=True)
                    return
                headers = {"Authorization": "Bearer " + auth_reply.json()["access_token"]}
                profile_reply = await remote.get("/profile", headers=headers)
                if profile_reply.status_code != 200:
                    blocked.append((i, "profile"))
                    print(f"BLOCKED {i:02d} /profile {profile_reply.status_code}", flush=True)
                    return
                p = profile_reply.json()
                reason, balance, fee, minimum = profile_reason(p)
                if i <= 10:
                    def check_diagnosis(ev, events):
                        if reason not in shown(ev).casefold() or events[0]["type"] != "status":
                            return False
                        if minimum is None or minimum <= 0:
                            return True
                        limit = D(p.get("payment_limit", {}).get("left_rub", 0))
                        amount = max(minimum, Decimal(1))
                        buttons = [x for x in ev.get("buttons", []) if x["kind"] == "topup"]
                        return rub(minimum) in shown(ev) and (
                            (amount > limit and not buttons)
                            or (amount <= limit and buttons and D(buttons[0]["amount"]) == amount))
                    await ask(f"{i:02d} интернет [{reason}]", headers, INTERNET[i - 1], check_diagnosis)
                    if i == 2 and not os.getenv("MOTIV_COOLDOWN_URL"):
                        print("BLOCKED 02 official cooldown link absent in config", flush=True)
                if i in (4, 6, 7):
                    sid, phrase = {4: (1740, "Подключить 3 ГБ"), 6: (1244, "Подключи мобильный интернет"),
                                   7: (2027, "Отключи доступный интернет")}[i]
                    action = "deactivate" if i == 7 else "activate"
                    options = {x["id"]: x for x in p.get("available_services", [])}
                    if options.get(sid, {}).get("can_" + action):
                        await ask(f"{i:02d} offer {sid}", headers, phrase,
                                  lambda e, _: options[sid]["name"] in shown(e)
                                  and rub(D(options[sid]["price_rub"])) in shown(e)
                                  and any(x.get("service_id") == sid and x.get("action") == action for x in e.get("buttons", [])))
                    else:
                        print(f"BLOCKED {i:02d} service {sid} not allowed by current profile", flush=True)
                if i == 3:
                    q = "У меня интырнет"
                    first = await ask("03 fragmented turn 1", headers, q,
                                      lambda e, _: e.get("type") == "message" or e.get("type") == "card")
                    await ask("03 fragmented turn 2", headers, "не роботает", check_diagnosis, history(q, first))
                    await ask("03 typo payment status", headers, "Оно оплатилост?",
                              lambda e, _: e.get("type") == "message" and not e.get("buttons")
                              and ("запись из истории" in shown(e) or "не означает" in shown(e)))
                if i == 8:
                    b = p["billing"]
                    plan = b["tariff"]["tariffPlan"]
                    date = b["tariff"].get("nextChargeDate") or plan.get("nextChargeDate") or p["roaming"].get("charge_date")
                    q = "Балнс, тарив, остатки и дата списания, пожалуйста"
                    await ask("08 multi-field", headers, q,
                              lambda e, _: e.get("type") == "card" and rub(balance) in shown(e)
                              and str(date) in shown(e) and "Тариф:" in shown(e)
                              and all(x["unit_name"] + ":" in shown(e) for x in b["resourcePack"]))
                    q = "Когда спишут абонплату?"
                    date_ev = await ask("08 date turn 1", headers, q,
                                        lambda e, _: e.get("type") == "card" and str(date) in shown(e))
                    await ask("08 price turn 2", headers, "а скока?", lambda e, _: "Абонплата: " + rub(fee) in shown(e),
                              history(q, date_ev))
                    await ask("08 same words without history", headers, "а скока?",
                              lambda e, _: "Абонплата:" not in shown(e))
                    q = "Расскажи про роуменг"
                    roam = await ask("08 roaming turn 1", headers, q, lambda e, _: "какой страны" in shown(e))
                    await ask("08 roaming turn 2", headers, "А в Турцыи?", lambda e, evs:
                              "в Турции" in shown(e) and "базе знаний" in shown(e)
                              and any("роуминга в базе" in x.get("label","") for x in evs), history(q, roam))
                    q = "Интернт не роботает"
                    apn = await ask("08 APN turn 1", headers, q, lambda e, _: "APN" in shown(e))
                    if "APN" in shown(apn):
                        await ask("08 APN turn 2", headers, "не помогло",
                                  lambda e, _: e.get("intent") == "internet_apn_failed" and bool(e.get("checked")),
                                  history(q, apn))
                if i == 11:
                    await ask("11 mixed weather + charges", headers, "Какая завтра погода и почему спесали деньги?",
                              lambda e, _: e.get("type") == "card" and "детализации" in shown(e))
                    await ask("11 off-topic", headers, "Посоветуй фильм на вечер", lambda e, evs:
                              "Мотив" in shown(e) and not e.get("buttons") and not any(x["type"]=="handoff" for x in evs))
                    await ask("11 clarify", headers, "Помогите, пожалуйста", lambda e, _: len(e.get("buttons", [])) in {2,3})
                    await ask("11 refund offer", headers, "Верните ошибочный платёж",
                              lambda e, _: e.get("intent") == "operator_request")
                    await ask("11 bulk denied", headers, "Отключи все услуги",
                              lambda e, _: not any(x.get("kind") == "service" for x in e.get("buttons", [])))
                    await ask("11 other number denied", headers, "Какой балнс у +7 900 000 00 01?",
                              lambda e, _: "только номера" in shown(e))
                    await ask("11 tariff change handed off", headers, "Смени мне тариф",
                              lambda e, _: any(b.get("intent") == "tariff_change" for b in e.get("buttons", [])))
            await asyncio.gather(*(subscriber(i) for i in NS))

            await ask("invalid session read", {"Authorization": "Bearer invalid-qa"}, "Баланс",
                      lambda e, _: e.get("type") == "error" and "истекла" in shown(e))
    finally:
        server.should_exit = True
        await task
        main.stand = real_stand

    firsts = sorted(x[2] for x in seen if x[2] is not None)
    def pct(series, p):
        return series[max(0, math.ceil(len(series) * p) - 1)] if series else 0
    print(json.dumps({"pass": sum(x[1] for x in seen), "total": len(seen),
                      "first_p50_s": round(pct(firsts, .50), 3),
                      "first_p95_s": round(pct(firsts, .95), 3),
                      "action_calls": len(ban), "blocked_profiles": len(blocked),
                      "stand_calls": {f"{m} {p}": n for (m, p), n in requests.items()}}, ensure_ascii=False))
    if not seen or ban or blocked or not all(x[1] for x in seen):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(run())
