import unittest

import numpy as np
from train_generations import contrast_votes, request_words, with_contrast


class GenerationTest(unittest.TestCase):
    def test_explicit_intent_wins_close_predictions(self):
        probs = np.full((1, 16), .005)
        probs[0, 9], probs[0, 4] = .45, .35
        result = with_contrast(probs, ['Отключите подписку и верните деньги за списание'], 2.1)
        self.assertEqual(result, [4])

    def test_contrasts(self):
        purchase = contrast_votes('Закончились гигабайты, добавьте пакет')
        modem = contrast_votes('Вообще не работает интернет на роутере')
        mistaken_payment = contrast_votes('Пополнил не на тот номер, деньги не пришли')
        self.assertGreater(purchase[14], purchase[13])
        self.assertGreater(modem[11], modem[1])
        self.assertGreater(mistaken_payment[0], mistaken_payment[5])

    def test_no_signal_preserves_probabilities(self):
        probs = np.full((1, 16), .01)
        probs[0, 6] = .85
        self.assertEqual(with_contrast(probs, ['некоторый текст'], 3.), [6])

    def test_normalization_keeps_negation(self):
        self.assertEqual(request_words('Здравствуйте, не пришло 200 рублей'), 'не пришло число рубль')

