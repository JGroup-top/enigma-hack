from copy import deepcopy
from decimal import Decimal
import unittest

from billing_rules import Billing, respond, route, safe_url


def profile(*, regional=False, ids=(1244,), gb=2, balances=('300',), unpaid=False):
    return {
        'regional_restriction': regional,
        'billing': {'balance': [{'sum': value} for value in balances],
                    'resourcePack': [{'unit_name': 'Гб', 'volume': gb, 'nominal': 20}],
                    'services': {'service': [{'id': i, 'is_blocked': False} for i in ids]},
                    'tariff': {'tariffPlan': {'name': 'Тест', 'nextChargeDate': '20.12.2026'}}},
        'roaming': {'status_id': 3 if unpaid else 0, 'tariff': {'constructor': {'abon': '500'}}},
        'payment_limit': {'left_rub': 15000},
        'available_services': [{'id': i, 'name': name, 'price_rub': price, 'period': 'разово',
                                'conditions': 'Условия стенда', 'can_activate': activate,
                                'can_deactivate': deactivate}
                               for i, name, price, activate, deactivate in (
                                   (1244, 'Мобильный интернет', 0, 1244 not in ids, 1244 in ids),
                                   (2027, 'Доступный интернет', 0, False, 2027 in ids),
                                   (1740, 'Пакет интернета 3 ГБ', 230, True, False),
                                   (1249, 'Досрочная перезагрузка тарифа', 500, True, False),
                                   (2102, 'Гороскоп дня', 15, False, True))]}


class BillingRulesTests(unittest.TestCase):
    def test_eight_reasons_order_and_button(self):
        cases = [
            ('regional', {'regional': True, 'ids': (2207,), 'gb': 0, 'unpaid': True}, 'link'),
            ('cooldown', {'ids': (2208,), 'gb': 0, 'unpaid': True, 'balances': ('-2',)}, 'link'),
            ('unpaid', {'gb': 0, 'unpaid': True, 'balances': ('-2',)}, 'topup'),
            ('empty', {'ids': (), 'gb': 0, 'balances': ('-2',)}, 'service'),
            ('debt', {'ids': (2027,), 'balances': ('-2',)}, 'topup'),
            ('no_internet', {'ids': (2027,)}, 'service'),
            ('restricted', {'ids': (1244, 2027)}, 'service'),
            ('apn', {}, 'reply'),
        ]
        for expected, params, button in cases:
            with self.subTest(expected=expected):
                b = Billing(profile(**params))
                self.assertEqual(b.diagnosis(), expected)
                event = b.internet({'regional': 'https://whitelist.motivtelecom.ru/',
                                    'cooldown': 'https://example.invalid/test'})
                self.assertEqual(event['buttons'][0]['kind'], button)

    def test_precise_topup_multiple_balances(self):
        b = Billing(profile(gb=0, unpaid=True, balances=('300.20', '6.80', '0')))
        self.assertEqual(b.minimum('unpaid'), Decimal('193.01'))
        self.assertEqual(b.internet()['buttons'][0]['amount'], 193.01)
        self.assertEqual(Billing(profile(balances=('-50.01', '0.01'))).minimum('debt'), Decimal('60.00'))

    def test_payment_floor_limit_and_nonpositive(self):
        p = profile(gb=0, unpaid=True, balances=('500',))
        b = Billing(p)
        self.assertEqual(b.minimum('unpaid'), Decimal('0.01'))
        self.assertEqual(b.internet()['buttons'][0]['amount'], 1.0)
        p['payment_limit']['left_rub'] = '0.50'
        self.assertNotIn('topup', [x['kind'] for x in Billing(p).internet()['buttons']])
        p['billing']['balance'][0]['sum'] = '600'
        self.assertNotIn('topup', [x['kind'] for x in Billing(p).internet()['buttons']])

    def test_card_returns_only_requested_profile_fields(self):
        bill = Billing(profile(gb="2.50", balances=("300.19", "-0.10")))
        cases = {
            "balance": [("Баланс", "300,09 ₽")],
            "tariff": [("Тариф", "Тест"), ("Абонплата", "500,00 ₽")],
            "date": [("Следующее списание", "20.12.2026")],
            "packs": [("Гб", "2,5 из 20")],
        }
        for field, expected in cases.items():
            with self.subTest(field=field):
                event = bill.facts({field})
                self.assertEqual(event["type"], "card")
                self.assertEqual([(r["label"], r["value"]) for r in event["rows"]], expected)

    def test_cards_charge_and_missing(self):
        p = profile()
        b = Billing(p)
        self.assertEqual(b.facts({'tariff', 'date'})['rows'][-1]['value'], '20.12.2026')
        self.assertEqual(b.facts({'balance'})['rows'][0]['value'], '300,00 ₽')
        self.assertIn('нет операций', b.charges('Почему списали?')['text'])
        p['detalization'] = {'operations': [
            {'name': 'Гороскоп дня', 'price': '15.00', 'date': '2026-12-01', 'service_id': 2102},
            {'name': 'Абонплата', 'price': 500, 'date': '2026-11-20'}]}
        card = Billing(p).charges('Почему списали 15,00 ₽?')
        self.assertEqual(card['rows'][0]['value'], '15,00 ₽')
        self.assertEqual([x['service_id'] for x in card['buttons']], [2102])

    def test_charges_filter_explicit_dates_and_amounts(self):
        p = profile()
        p["detalization"] = {"operations": [
            {"name": "Гороскоп дня", "price": "15.00", "date": "2026-12-01T10:00:00Z", "service_id": 2102},
            {"name": "Абонплата", "price": 500, "date": "01.12.2026"},
        ]}
        bill = Billing(p)
        for question in ("За что списали 777?", "Почему списали 03.12.2026?",
                         "Почему списали 15 ₽ 03.12.2026?", "Почему списали 31.02.2026?"):
            with self.subTest(question=question):
                reply = bill.charges(question)
                self.assertIn("Не нашёл", reply["text"])
                self.assertNotIn("service", [button["kind"] for button in reply["buttons"]])
        for question in ("За что списали 15?", "Почему списали 15 ₽ 01.12.2026?"):
            with self.subTest(question=question):
                reply = bill.charges(question)
                self.assertEqual(reply["rows"][0]["value"], "15,00 ₽")
                self.assertEqual(reply["buttons"][0]["service_id"], 2102)

    def test_buttons_require_profile_permissions_and_no_bulk(self):
        p = profile()
        b = Billing(p)
        before = deepcopy(p)
        event = respond(b, 'service', 'Подключить 3 ГБ')
        self.assertEqual(event['buttons'][0]['service_id'], 1740)
        self.assertIn('SMS', event['text'])
        self.assertEqual(p, before)
        self.assertTrue(all(x['kind'] == 'reply' for x in respond(b, 'service', 'Отключи все услуги')['buttons']))
        p['available_services'][2]['can_activate'] = False
        self.assertNotIn('buttons', respond(Billing(p), 'service', 'Подключить 3 ГБ'))

    def test_router_and_official_links(self):
        for phrase, target in [
            ('Привет', 'clarify'), ('Не работает интернет', 'internet'),
            ('Настройки точки доступа не помогли', 'apn_failed'),
            ('Почему списали 15 ₽?', 'charges'), ('Подключить 3 ГБ', 'service'),
            ('Какие услуги могу отключить?', 'available'),
            ('Тариф, баланс, остатки, дата списания', 'facts'), ('Верните деньги', 'handoff'),
            ('Баланс +7 (900) 000-00-11', 'number')]:
            self.assertEqual(route(phrase)[0], target)
        self.assertIsNone(safe_url('https://whitelist.motivtelecom.ru@external.invalid/'))
        self.assertIsNone(safe_url('https://external.invalid/'))
        self.assertEqual(safe_url('https://whitelist.motivtelecom.ru/'), 'https://whitelist.motivtelecom.ru/')


if __name__ == '__main__':
    unittest.main()
