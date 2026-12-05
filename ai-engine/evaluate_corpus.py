"""Evaluate the production SGD pair without training on the fixed holdout."""

import argparse
import hashlib
import json
from pathlib import Path


CLASSES = tuple(range(16))


def validation_split(rows):
    """Keep every group together and reserve about one fifth of training data."""
    groups = {}
    for row in rows:
        groups.setdefault(row["group_id"], []).append(row)
    validation = {key for key in groups if int(hashlib.sha256(("validation:" + key).encode()).hexdigest(), 16) % 5 == 0}
    return ([row for row in rows if row["group_id"] not in validation],
            [row for row in rows if row["group_id"] in validation])


def choose_threshold(rows, predictions):
    """Maximize correct intent and route on validation; prefer higher coverage on ties."""
    if not rows:
        raise ValueError("Validation split is empty")
    scores = []
    for threshold in range(101):
        covered = [(row, prediction) for row, prediction in zip(rows, predictions)
                   if prediction["confidence"] >= threshold]
        correct = sum(row["intent_id"] == prediction["intentId"] and
                      row["decision"] == prediction["decision"] for row, prediction in covered)
        # A rejected prediction counts as an incorrect route unless the gold route is clarify.
        correct += sum(row["decision"] == "clarify" for row, prediction in zip(rows, predictions)
                       if prediction["confidence"] < threshold)
        scores.append((correct, len(covered), -threshold, threshold))
    return max(scores)[-1]


def metrics(rows, predictions, threshold):
    if not rows or len(rows) != len(predictions):
        raise ValueError("Predictions must match nonempty evaluation rows")
    matrix = [[0] * 16 for _ in CLASSES]
    decisions = 0
    routed = 0
    for row, prediction in zip(rows, predictions):
        gold, predicted = row["intent_id"], prediction["intentId"]
        matrix[gold][predicted] += 1
        decisions += row["decision"] == prediction["decision"]
        route = "clarify" if prediction["confidence"] < threshold else prediction["decision"]
        routed += row["decision"] == route
    count = len(rows)
    f1 = []
    for i in CLASSES:
        tp = matrix[i][i]
        denominator = sum(matrix[i]) + sum(line[i] for line in matrix)
        f1.append(2 * tp / denominator if denominator else 0)
    return {"size": count, "class_sizes": {str(i): sum(matrix[i]) for i in CLASSES},
            "macro_f1_16": sum(f1) / 16, "intent_accuracy": sum(matrix[i][i] for i in CLASSES) / count,
            "decision_accuracy": decisions / count, "routed_decision_accuracy": routed / count,
            "confusion_matrix": matrix}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import distributed
    import engine

    rows = [json.loads(line) for line in args.corpus.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len({row["id"] for row in rows}) != len(rows) or any(row["split"] not in ("train", "holdout") for row in rows):
        raise ValueError("Invalid corpus IDs or splits")
    train = [row for row in rows if row["split"] == "train"]
    holdout = [row for row in rows if row["split"] == "holdout"]
    if not train or not holdout or {row["group_id"] for row in train} & {row["group_id"] for row in holdout}:
        raise ValueError("Empty or overlapping train/holdout groups")
    fit, validation = validation_split(train)
    if not fit or not validation:
        raise ValueError("Empty fit or validation split")

    def predict(training, target):
        samples = engine.SEEDS + [{"text": row["text"], "intent_id": row["intent_id"],
                                   "decision": row["decision"]} for row in training]
        weights = distributed.train_shard(samples, distributed.state(distributed.blank()))["weights"]
        model = distributed.DistributedClassifier(weights, engine.policy_decision, engine.INTENTS)
        return model.predict([row["text"] for row in target])

    threshold = choose_threshold(validation, predict(fit, validation))
    predictions = predict(train, holdout)
    report = {"model": "distributed.py SGD pair, 3 epochs, random_state=42",
              "corpus_sha256": hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
              "seed_count": len(engine.SEEDS), "fit_count": len(fit), "validation_count": len(validation),
              "train_count": len(train), "holdout_count": len(holdout), "threshold_percent": threshold,
              "holdout": metrics(holdout, predictions, threshold)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "holdout"} |
                     {"holdout": {key: value for key, value in report["holdout"].items() if key != "confusion_matrix"}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
