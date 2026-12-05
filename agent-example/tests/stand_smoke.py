"""Opt-in check of local /chat against organizer test profiles; does not mutate them."""
import asyncio
import json
import os

import httpx
import main

QUERIES = {
    1: [('Не работает интернет', 'белые списки')],
    2: [('Не работает интернет', 'охлаждения')],
    3: [('Не работает интернет', '193,01 ₽'), ('Сколько пополнить?', '193,01 ₽')],
    4: [('Не работает интернет', '230,00 ₽'), ('Подключить 3 ГБ', '230,00 ₽')],
    5: [('Не работает интернет', '60,00 ₽')],
    6: [('Не работает интернет', '"service_id": 1244')],
    7: [('Не работает интернет', '"service_id": 2027')],
    8: [('Не работает интернет', 'inet.ycc.ru'),
        ('Настройки точки доступа не помогли', 'internet_apn_failed'),
        ('Тариф, баланс, остатки, дата списания', '640,00 ₽')],
    9: [('Не работает интернет', '97,50 ₽')],
    10: [('Не работает интернет', 'охлаждения')],
    11: [('Почему списали 15,00 ₽?', '"service_id": 2102'),
         ('Отключить Гороскоп дня', '"service_id": 2102'),
         ('Верните деньги', 'operator_request'),
         ('Баланс +7 900 000 00 01', 'только номера'),
         ('Специалист', 'Что хотите проверить?')],
}


async def run():
    auth = (os.environ['CLIENT_ID'], os.environ['CLIENT_SECRET'])
    concurrency = asyncio.Semaphore(3)
    calls = []
    real_stand = main.stand

    async def read_only(method, path, token, **kwargs):
        calls.append((method, path))
        assert (method, path) == ('GET', '/profile')
        return await real_stand(method, path, token, **kwargs)

    main.stand = read_only
    try:
        async with (
            httpx.AsyncClient(base_url=main.STAND_URL, timeout=16) as remote,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app),
                              base_url='http://local-agent', trust_env=False) as local
        ):
            async def check(i):
                async with concurrency:
                    r = await remote.post('/oauth/token', auth=auth, data={
                        'grant_type': 'password', 'username': str(9000000000 + i),
                        'password': os.getenv('TEST_SUBSCRIBER_PASSWORD', 'motiv2026')})
                    assert r.status_code == 200, (i, 'oauth', r.status_code)
                    auth_header = {'Authorization': 'Bearer ' + r.json()['access_token']}
                    for question, expected in QUERIES[i]:
                        result = await local.post('/chat', json={'message': question}, headers=auth_header)
                        events = [json.loads(line[6:]) for line in result.text.splitlines() if line.startswith('data: ')]
                        assert result.status_code == 200 and expected in json.dumps(events, ensure_ascii=False), (i, question, events)
                    return len(QUERIES[i])
            totals = await asyncio.gather(*(check(i) for i in QUERIES))
    finally:
        main.stand = real_stand
    print(f'{sum(totals)} live /chat checks; {len(QUERIES)} test profiles; {len(calls)} GET /profile requests; zero action calls.')


if __name__ == '__main__':
    asyncio.run(run())
