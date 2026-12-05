#!/usr/bin/env python3
"""Export final contest labels from the VPS SQLite database to submission.csv."""

import argparse
import csv
import io
import os
import shlex
import sqlite3
import subprocess
import sys
from pathlib import Path
from urllib.parse import quote


def export_csv(db_path: Path, allow_incomplete: bool) -> tuple[str, int]:
    if not db_path.is_file():
        raise ValueError(f"База не найдена: {db_path}")

    uri = "file:" + quote(str(db_path.resolve()), safe="/") + "?mode=ro"
    with sqlite3.connect(uri, uri=True, timeout=15) as con:
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA busy_timeout=15000")
        con.execute("BEGIN")
        cards = con.execute(
            "SELECT id, target_votes FROM cards WHERE source='contest' ORDER BY id"
        ).fetchall()
        if len(cards) != 150:
            raise ValueError(f"В базе {len(cards)} конкурсных карточек вместо 150")

        votes = {}
        for row in con.execute(
            "SELECT v.card_id, v.intent_id, v.decision, COUNT(*) AS count "
            "FROM votes v JOIN cards c ON c.id=v.card_id "
            "WHERE c.source='contest' "
            "GROUP BY v.card_id, v.intent_id, v.decision"
        ):
            votes.setdefault(row["card_id"], []).append(row)

        resolutions = {
            row["card_id"]: row
            for row in con.execute(
                "SELECT r.card_id, r.intent_id, r.decision "
                "FROM resolutions r JOIN cards c ON c.id=r.card_id "
                "WHERE c.source='contest'"
            )
        }

    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(("id", "intent_id", "decision"))
    incomplete = 0
    for card in cards:
        card_id = card["id"]
        final = resolutions.get(card_id)
        if final is None:
            card_votes = votes.get(card_id, [])
            total = sum(row["count"] for row in card_votes)
            top = max(card_votes, key=lambda row: row["count"], default=None)
            if total >= card["target_votes"] and top and top["count"] * 5 >= total * 4:
                final = top
        if final is None:
            incomplete += 1
            writer.writerow((card_id, "", ""))
        else:
            writer.writerow((card_id, final["intent_id"], final["decision"]))

    if incomplete and not allow_incomplete:
        raise ValueError(
            f"Нет итоговой метки для {incomplete} из 150 карточек. "
            "Для черновой таблицы добавьте --allow-incomplete."
        )
    return output.getvalue(), incomplete


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh", help="SSH-адрес VPS, например user@example.com")
    parser.add_argument("--compose", default="compose.hub.yaml", help="Путь к Compose-файлу на VPS")
    parser.add_argument("--service", default="labeling", help="Имя сервиса с SQLite")
    parser.add_argument("--db", default=os.getenv("DB_PATH", "/data/enigma.sqlite3"), help="Путь к SQLite внутри контейнера или локально")
    parser.add_argument("--output", default="submission.csv", help="Локальный CSV-файл; '-' означает stdout")
    parser.add_argument("--allow-incomplete", action="store_true", help="Оставить пустые поля у незавершённых карточек")
    args = parser.parse_args()

    try:
        if args.ssh:
            if args.ssh.startswith("-"):
                raise ValueError("Некорректный SSH-адрес")
            command = shlex.join([
                "docker", "compose", "-f", args.compose, "exec", "-T", args.service,
                "python3", "-", "--db", args.db, "--output", "-",
                *(["--allow-incomplete"] if args.allow_incomplete else []),
            ])
            result = subprocess.run(
                ["ssh", "-T", args.ssh, command],
                input=Path(__file__).read_bytes(), capture_output=True, check=False,
            )
            if result.returncode:
                raise RuntimeError(result.stderr.decode("utf-8", errors="replace").strip() or f"SSH завершился с кодом {result.returncode}")
            data = result.stdout.decode("utf-8")
            rows = list(csv.reader(io.StringIO(data)))
            if len(rows) != 151 or rows[0] != ["id", "intent_id", "decision"] or any(len(row) != 3 for row in rows[1:]):
                raise ValueError("Сервер вернул некорректный CSV")
            if result.stderr:
                sys.stderr.buffer.write(result.stderr)
        else:
            data, incomplete = export_csv(Path(args.db), args.allow_incomplete)
            if incomplete:
                print(f"Черновая выгрузка: {incomplete} карточек без итоговой метки", file=sys.stderr)

        if args.output == "-":
            sys.stdout.write(data)
        else:
            destination = Path(args.output)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(destination.name + ".tmp")
            try:
                temporary.write_text(data, encoding="utf-8", newline="")
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
            print(f"Сохранено: {destination} ({len(data.splitlines()) - 1} строк)", file=sys.stderr)
        return 0
    except (OSError, ValueError, RuntimeError, sqlite3.Error, UnicodeError) as error:
        print(f"Ошибка выгрузки: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
