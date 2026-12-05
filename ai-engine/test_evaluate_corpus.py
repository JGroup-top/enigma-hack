import unittest

from evaluate_corpus import choose_threshold, metrics, validation_split


class EvaluationTests(unittest.TestCase):
    def test_validation_keeps_groups_together(self):
        rows = [{"group_id": str(i // 2), "id": str(i)} for i in range(100)]
        fit, validation = validation_split(rows)
        self.assertTrue(fit and validation)
        self.assertFalse({row["group_id"] for row in fit} & {row["group_id"] for row in validation})

    def test_threshold_uses_validation_only(self):
        rows = [{"intent_id": 1, "decision": "self"}, {"intent_id": 2, "decision": "clarify"}]
        predictions = [{"intentId": 1, "decision": "self", "confidence": 80},
                       {"intentId": 3, "decision": "self", "confidence": 30}]
        self.assertEqual(choose_threshold(rows, predictions), 31)

    def test_macro_f1_includes_absent_classes(self):
        rows = [{"intent_id": 1, "decision": "self"}]
        predictions = [{"intentId": 1, "decision": "self", "confidence": 90}]
        result = metrics(rows, predictions, 50)
        self.assertEqual(result["macro_f1_16"], 1 / 16)
        self.assertEqual(result["decision_accuracy"], 1)
        self.assertEqual(result["confusion_matrix"][1][1], 1)


if __name__ == "__main__":
    unittest.main()
