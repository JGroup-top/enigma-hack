"""Small typo-tolerant windows for intent terms and billing catalogue names."""
import re

WORD = re.compile(r"[^\W_]+", re.UNICODE)
WINDOW_WORD = re.compile(r"\d+|[^\W\d_]+", re.UNICODE)
CLAUSE = re.compile(r"[.!?;\n]+")
ERROR_PERCENT = 20


def words(text: str) -> tuple[str, ...]:
    return tuple(WINDOW_WORD.findall(text.casefold().replace("ё", "е")))


def edit_distance(a: str, b: str) -> int:
    """Insertion, deletion, substitution or one adjacent transposition."""
    rows = [list(range(len(b) + 1))]
    for i, ca in enumerate(a, 1):
        row = [i]
        for j, cb in enumerate(b, 1):
            value = min(row[-1] + 1, rows[-1][j] + 1, rows[-1][j - 1] + (ca != cb))
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                value = min(value, rows[-2][j - 2] + 1)
            row.append(value)
        rows.append(row)
    return rows[-1][-1]


def token_cost(actual: str, expected: str, percent: int = ERROR_PERCENT) -> int | None:
    if actual == expected:
        return 0
    # Short connectors, negations, and any number must match exactly.
    if min(len(actual), len(expected)) < 4 or not actual.isalpha() or not expected.isalpha():
        return None
    budget = max(1, len(expected) * percent // 100)
    if budget == 0 or abs(len(actual) - len(expected)) > budget:
        return None
    cost = edit_distance(actual, expected)
    return cost if cost <= budget else None


def window_cost(message: str, phrase: str, percent: int = ERROR_PERCENT) -> int | None:
    """Best same-length word window. Do not mix separate sentences or change numbers."""
    target = words(phrase)
    if not target:
        return None
    best = None
    for clause in CLAUSE.split(message):
        actual = words(clause)
        for i in range(len(actual) - len(target) + 1):
            costs = [token_cost(got, expected, percent) for got, expected in zip(actual[i:i + len(target)], target)]
            if None not in costs:
                value = sum(costs)
                if value == 0:
                    return 0
                best = value if best is None else min(best, value)
    return best


def correct_words(message: str, vocabulary: frozenset[str]) -> str:
    """Correct a token only when its closest canonical word is unique."""
    if len(message) > 400:
        return message
    def replace(match):
        value = match[0]
        if len(value) < 4 or value in vocabulary or not value.isalpha():
            return value
        closest = []
        best = None
        for expected in vocabulary:
            score = token_cost(value, expected)
            if score is None:
                continue
            if best is None or score < best:
                best, closest = score, [expected]
            elif score == best:
                closest.append(expected)
        return closest[0] if len(closest) == 1 else value
    return WORD.sub(replace, message)
