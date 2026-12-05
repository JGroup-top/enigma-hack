"""Build a reproducible evaluation corpus from a completed human-label export."""

import argparse
import csv
import hashlib
import json
import re
from collections import Counter
from pathlib import Path


INTENTS = (
    "Непонятно", "Интернет не работает", "Узнать тариф", "Нет связи",
    "Оспорить списание", "Платёж не зачислился", "Блокировка и разблокировка номера",
    "Медленный интернет", "Сменить тариф", "Отключить услугу", "Роуминг",
    "Настройки и режим модема", "Дата списания абонплаты",
    "Ограничение, исчерпан пакет", "Подключить услугу или пакет", "Проверить баланс",
)
DECISIONS = {"self", "clarify", "handoff"}


def tokens(text):
    return set(re.findall(r"[а-яёa-z0-9]+", text.casefold()))


def holdout(card_id):
    # Same split as ai-engine/engine.py. Never change this for an existing corpus.
    return int(hashlib.sha256(card_id.encode()).hexdigest(), 16) % 5 == 0


def group_splits(rows):
    """Promote all near duplicates to holdout when any member is held out."""
    words = [tokens(row["text"]) for row in rows]
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(rows)):
        for j in range(i):
            overlap = len(words[i] & words[j])
            if words[i] and words[j] and overlap / len(words[i] | words[j]) >= .8:
                parent[root(i)] = root(j)
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(root(i), []).append(row)
    for group in groups.values():
        split = "holdout" if any(row["split"] == "holdout" for row in group) else "train"
        for row in group:
            row["split"] = split
            row["group_id"] = min(item["id"] for item in group)
    return rows


def build(messages, labels):
    if not messages or set(messages) != set(labels):
        raise ValueError("IDs сообщений и итоговых меток должны совпадать и быть непустыми")
    rows = []
    for card_id, message in sorted(messages.items()):
        intent, decision = labels[card_id]
        if intent not in range(16) or decision not in DECISIONS:
            raise ValueError(f"Некорректная метка: {card_id}")
        rows.append({"id": card_id, "text": message, "history": [], "topic": INTENTS[intent],
                     "intent_id": intent, "decision": decision, "split": "holdout" if holdout(card_id) else "train"})
    # Keep identical or very similar messages in the same split. A holdout group
    # takes precedence, so near duplicates cannot leak into training.
    return group_splits(rows)


def load(messages_path, labels_path):
    with messages_path.open(newline="", encoding="utf-8-sig") as source:
        messages = {}
        for row in csv.DictReader(source):
            if not row.get("id") or not row.get("text") or row["id"] in messages:
                raise ValueError("Пустое или повторное сообщение")
            messages[row["id"]] = row["text"]
    with labels_path.open(newline="", encoding="utf-8-sig") as source:
        labels = {}
        for row in csv.DictReader(source):
            card_id = row.get("id")
            if not card_id or card_id in labels or not row.get("intent_id") or not row.get("decision"):
                raise ValueError(f"Неподтверждённая или повторная метка: {card_id}")
            try:
                labels[card_id] = (int(row["intent_id"]), row["decision"])
            except ValueError as exc:
                raise ValueError(f"Некорректный intent_id: {card_id}") from exc
    return build(messages, labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--messages", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = load(args.messages, args.labels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps({"messages_sha256": hashlib.sha256(args.messages.read_bytes()).hexdigest(),
                      "labels_sha256": hashlib.sha256(args.labels.read_bytes()).hexdigest(),
                      "counts": dict(Counter(row["split"] for row in rows))}, ensure_ascii=False))


if __name__ == "__main__":
    main()
