import tempfile
import unittest
from pathlib import Path

from build_corpus import build, holdout, load


class CorpusTests(unittest.TestCase):
    def test_requires_matching_verified_labels(self):
        with self.assertRaises(ValueError):
            build({"m001": "Баланс?"}, {})

    def test_grouped_paraphrases_never_cross_splits(self):
        train_id = next(f"m{i}" for i in range(1000) if not holdout(f"m{i}"))
        test_id = next(f"m{i}" for i in range(1000) if holdout(f"m{i}"))
        rows = build({train_id: "Сколько у меня на счету?", test_id: "Сколько у меня на счету?"},
                     {train_id: (15, "self"), test_id: (15, "self")})
        self.assertEqual({row["split"] for row in rows}, {"holdout"})
        self.assertEqual({row["group_id"] for row in rows}, {min(train_id, test_id)})
        self.assertTrue(all(row["history"] == [] and row["topic"] == "Проверить баланс" for row in rows))

    def test_incomplete_export_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            messages, labels = Path(directory) / "messages.csv", Path(directory) / "labels.csv"
            messages.write_text('id,text\nm001,Баланс?\n', encoding="utf-8")
            labels.write_text('id,intent_id,decision\nm001,,\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                load(messages, labels)


if __name__ == "__main__":
    unittest.main()
