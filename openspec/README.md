# OpenSpec проекта

Текущий change — [build-motiv-agent](changes/build-motiv-agent/tasks.md). В нём находятся proposal, design, задачи и проверяемые сценарии.

## Каталоги и ответственность

| Каталог | Что реализуем | Итерации |
| --- | --- | --- |
| `team-kit/agent-example/` | HTTP чат, маршрутизация, правила биллинга, классификатор и LLM | 1–4, 6–11 |
| `team-kit/agent-example/tests/` | Контрактные тесты, восемь профилей, тематический корпус и атаки | 1–11 |
| `team-kit/app/src/` | SSE, карточки, кнопки, подтверждение и передача оператору | 1, 4–6, 11 |
| `team-kit/docker-compose.yml` | Совместный запуск и конфигурация | 11 |

Текущий каталог содержит только пример агента и макет приложения. Упомянутые в design `ai-engine/`, `labeling-site/` и `files/intents.md` находятся в другом репозитории команды и здесь пока отсутствуют. Их интерфейс проверяется при интеграции в итерации 7–8.

## Запуск тестов агента

Из корня клона установите зависимости командой
`python -m pip install -r agent-example/requirements.txt`, затем запустите
`python -m unittest discover -s agent-example/tests -v`.
