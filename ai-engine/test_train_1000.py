import tempfile
import unittest
from pathlib import Path

from train_1000 import accepted, choose, expand, quotas, write


class Train1000Tests(unittest.TestCase):
    def test_expands_alternatives(self):
        self.assertEqual(list(expand('У меня [нет сети/нет сигнала] [сегодня/со вчера]')),
                         ['У меня нет сети сегодня', 'У меня нет сети со вчера',
                          'У меня нет сигнала сегодня', 'У меня нет сигнала со вчера'])

    def test_balances_16_classes_to_an_exact_target(self):
        train = [{'intent_id': k} for k in range(16)]
        result = quotas(train, [])
        self.assertEqual(sum(result.values()), 984)
        self.assertEqual(set(result.values()), {61, 62})

    def test_dedup_at_import_ignores_case_punctuation_and_yo(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'examples.json'
            write(p, [{'text':'СЧЁТ?', 'intent_id':15, 'decision':'self'}])
            with self.assertRaisesRegex(ValueError, 'repeated'):
                accepted([], [], {'счет'}, p)

    def test_fails_when_templates_cannot_fill_quota(self):
        import train_1000
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d, patch.object(train_1000, 'quotas', return_value={1:2}):
            p = Path(d) / 'examples.txt'
            p.write_text('1s|Мобильный интернет исчез|Мобильный интернет исчез!', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, '1 of 2'):
                choose([], [], set(), p)

