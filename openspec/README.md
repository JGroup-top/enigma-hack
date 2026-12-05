# OpenSpec проекта

Текущий change — [build-motiv-agent](changes/build-motiv-agent/tasks.md). В нём находятся proposal, design, задачи и проверяемые сценарии.

## Каталоги и ответственность

| Каталог | Что реализуем | Итерации |
| --- | --- | --- |
| `team-kit/agent-example/` | HTTP чат, маршрутизация, правила биллинга, классификатор и LLM | 1–4, 6–11 |
| `team-kit/agent-example/tests/` | Контрактные тесты, восемь профилей, тематический корпус и атаки | 1–11 |
| `team-kit/app/src/` | SSE, карточки, кнопки, подтверждение и передача оператору | 1, 4–6, 11 |
| `team-kit/docker-compose.yml` | Совместный запуск и конфигурация | 11 |

`ai-engine/` перенесён в этот репозиторий из EnigmaHack. `files/intents.md` тоже перенесён; `labeling-site/` пока находится в отдельном проекте команды. Для обучения движок требует SQLite-базу сайта разметки (путь `DB_PATH`), а для запуска сервера — `ENGINE_ADMIN_USER` и `ENGINE_ADMIN_PASSWORD`. В распределённом режиме также нужен `ENGINE_WORKER_TOKEN`; для локального режима укажите `ENGINE_MODE=local`. См. `ai-engine/README.md`. Данные подтверждённой разметки и обученная модель в репозиторий не добавлены.

## Запуск тестов агента

Установить зависимости из `team-kit/agent-example/requirements.txt`, затем выполнить из корня проекта `python3 -m unittest discover -s team-kit/agent-example/tests -v`.
