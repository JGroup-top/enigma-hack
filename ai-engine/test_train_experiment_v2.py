import unittest

from train_experiment_v2 import domain_rows, normalize, pipeline, split

class IntentFeaturesTest(unittest.TestCase):
    def test_normalization(self):
        self.assertEqual(normalize('  СЧЁТ: за что? '), 'счет за что')

    def test_pairs_distinguish_intents(self):
        slow, payment, amount, date = domain_rows([
            'Мобильный интернет тормозит', 'Пополнение не пришло',
            'За что списали?', 'Когда спишут абонплату?'])
        self.assertIn('data:slow', slow)
        self.assertIn('paid:missing', payment)
        self.assertIn('charge:dispute', amount)
        self.assertIn('charge:date', date)
        self.assertNotIn('charge:dispute', date)

    def test_folds_do_not_split_groups(self):
        rows = [{'intent_id': k, 'group_id': f'{k}:{g}'} for k in range(2) for g in range(6) for _ in range(2)]
        for t, v in split(rows, 3, 42):
            self.assertFalse({rows[i]['group_id'] for i in t} & {rows[i]['group_id'] for i in v})

    def test_candidate_accepts_unseen_and_empty_text(self):
        clf = pipeline('domain-low').fit(['СПИСАЛИ деньги', 'Почему списали?', 'нет сети', 'нет связи'], [4,4,3,3])
        self.assertEqual(len(clf.predict(['Что-то новое', ''])), 2)

