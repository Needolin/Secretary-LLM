# tests_with_key — локальный стресс-набор Secretary-LLM

Эта папка содержит сценарии с ожидаемыми результатами и запускаемые тесты для проверки длинных последовательностей команд расписания.

## Запуск в Windows

Открой PowerShell в корне `Secretary-LLM` и выполни:

```powershell
python tests_with_key/run_tests.py
```

Скрипт запускает:

1. Все существующие тесты проекта из `tests/`.
2. Дополнительные сквозные сценарии из `tests_with_key/`.

Интернет и API-ключ Cloud.ru для локальных проверок не нужны: тесты создают отдельный временный `schedules.json` и используют детерминированный режим агентов. Настоящие вызовы Cloud.ru не выполняются, рабочее расписание не меняется.

## Где искать результаты

После запуска появятся:

- `tests_with_key/reports/latest_report.txt` — удобный краткий отчёт;
- `tests_with_key/reports/latest_report.json` — машинно-читаемые результаты, ошибки и traceback;
- `tests_with_key/reports/report_YYYYMMDD_HHMMSS.*` — история запусков;
- `logs/agent_trace.jsonl` — журнал действий агентов при работе веб-приложения.

## Что проверяется

Список сценариев с командами и ожидаемым состоянием находится в `scenarios.json`. В него входят перенос ручного события с уточнением «вечер», перенос только по дню с сохранением времени, конфликтный перенос, одинаковые названия и запрет на перепутывание event/task при продолжении диалога.

Чтобы прогнать только эту папку:

```powershell
python -m unittest discover -s tests_with_key -p "test_*.py" -v
```

## Журнал агентов

Журнал включён по умолчанию. Управляется переменными окружения:

```dotenv
SECRETARY_AGENT_TRACE=1
SECRETARY_TRACE_FILE=logs/agent_trace.jsonl
SECRETARY_TRACE_PROMPTS=1
```

- `SECRETARY_AGENT_TRACE=0` полностью отключает трассировку.
- `SECRETARY_TRACE_FILE` задаёт путь к JSONL-файлу (можно абсолютный).
- `SECRETARY_TRACE_PROMPTS=0` отключает запись полных рабочих поручений; останутся хеши, размеры, маршруты, аргументы функций, результаты и ошибки.

Основные типы записей:

| Событие | Что показывает |
|---|---|
| `request.started` / `request.finished` | Границы пользовательского запроса и trace ID |
| `request.context_loaded` | Размер истории, расписание, наличие незавершённого действия |
| `orchestrator.route_selected` | Выбранный маршрут и причина/параметры |
| `orchestrator.entity_resolved` | Какой event/task ID был выбран |
| `agent.input_received` / `agent.work_order` | Что получил специализированный агент и его поручение |
| `agent.tool_call.received` | Какой Function Calling вернула модель и исходные аргументы |
| `agent.tool_call.validated` | Аргументы после проверки Pydantic-схемой |
| `agent.tool_call.completed` | Итог инструмента и время выполнения |
| `agent.llm_fallback` | Почему агент перешёл на детерминированный fallback |
| `agent.operation.failed` | Ошибка операции хранилища/агента и traceback |

Журнал **не содержит скрытые внутренние рассуждения модели**. Вместо chain-of-thought записываются проверяемые входные поручения, выбранные маршруты, вызовы функций, валидированные аргументы, результаты и ошибки. Это позволяет увидеть, что агент получил и сделал, не сохраняя приватные внутренние рассуждения.

Записи могут содержать расписание, тексты команд и названия событий. API-ключи и поля с именами `api_key`, `secret`, `password`, `authorization` и токенами автоматически редактируются, но перед отправкой логов проверь их на личные данные.

В PowerShell смотреть лог в реальном времени можно так:

```powershell
Get-Content .\logs\agent_trace.jsonl -Wait
```

## Проверка с реальной LLM (необязательно)

Локальные unit/scenario-тесты выше не обращаются к Cloud.ru. Чтобы отдельно проверить реальный Function Calling на изолированном тестовом расписании:

```powershell
python tests_with_key/run_live_smoke.py
```

Для этого нужен `CLOUD_API_KEY` в `.env` и установленные зависимости проекта. Скрипт отправляет несколько запросов к Cloud.ru (это может расходовать токены), создаёт временную базу в системной папке и **не изменяет рабочий `schedules.json`**. Он проверяет перенос события через уточнения «вск вечер» → «на вечер!» → «в 18 00 начало, длительность всё та же».

Результаты live-проверки:
- `tests_with_key/reports/live_latest_report.txt`;
- `tests_with_key/reports/live_latest_report.json`;
- `logs/live_test_trace.jsonl`.

### Важно: HTTP/API-тесты и реальные LLM

Обычный набор тестов не должен отправлять команды в Cloud.ru. Тесты endpoint
`/api/command` подменяют `orchestrator.run` и отдельно проверяют два контракта:

- результат `not_implemented` возвращается как HTTP 501;
- успешный результат `ok` возвращается как HTTP 200.

Это исключает зависимость результата теста от наличия API-ключа, выбранной модели,
сети и случайной классификации свободной команды. Реальные Function Calling
проверяются только отдельными сценариями `run_live_smoke.py`.

## Длинные adversarial-прогоны через Cloud.ru

`live_scenarios.json` — каталог из 14 цепочек (78 последовательных сообщений). В отличие от обычных тестов, они создают агента с `enable_agent_llms=True` и используют модели, настроенные в твоём `.env`. Между репликами runner сохраняет `chat_history`, `working_state` и эпизоды `agent_memory`, то есть имитирует продолжительный диалог приложения.

Сценарии покрывают:

- недельное расписание из семи событий и индивидуальные цвета;
- все события → тематическая группа → точное название;
- несколько уточнений переноса и дальнейшие вопросы без изменения расписания;
- продолжение ссылки на событие из другого чата того же расписания;
- дедлайн с точным временем и цветом, последующее изменение времени и названия после ряда read-only сообщений;
- одинаковые названия, требующие выбора конкретного события;
- конфликтный перенос и безопасную альтернативу;
- невозможное ограничение «не больше одного события в день» без удаления записей;
- перенос только по дню с сохранением времени, затем относительный сдвиг на минуты;
- уточнение длительности тренировки и защиту от повторного создания;
- границу палитры: девять событий при восьми доступных цветах;
- точную фразу «сделай все события разным цветом» и последующий ответ «Коралловый» без активного уточнения;
- новый самостоятельный запрос, поступивший во время старого неразрешённого уточнения;
- перекраску событий при наличии дедлайнов: задачи должны оставаться неизменными.

### Перед live-запуском

1. Установи зависимости проекта:

```powershell
python -m pip install -r requirements.txt
```

2. Убедись, что в корне проекта лежит твой локальный `.env` с `CLOUD_API_KEY`. Не отправляй этот файл и не добавляй его в архив/репозиторий.
3. Сначала посмотри список и длительность сценариев, без вызова моделей:

```powershell
python tests_with_key/run_live_adversarial.py --list
```

4. Live-runner заранее проверяет наличие LangChain/LangGraph, ключа и успешных Function Calling. Если модельные вызовы падают и агент уходит в детерминированный fallback, сценарий помечается как FAIL, а не как ложный PASS.
5. Для начала запусти один самый релевантный сценарий, например цвета:

```powershell
python tests_with_key/run_live_adversarial.py --case weekly_colors_bulk_and_followups
```

Другие полезные точечные прогоны:

```powershell
python tests_with_key/run_live_adversarial.py --case deadline_time_color_and_rename_long_chain
python tests_with_key/run_live_adversarial.py --case manual_event_move_long_context
python tests_with_key/run_live_adversarial.py --case cross_chat_memory_after_mutation
python tests_with_key/run_live_adversarial.py --case bulk_event_recolor_keeps_deadlines_and_is_idempotent
python tests_with_key/run_live_adversarial.py --case new_command_supersedes_pending_ambiguity
python tests_with_key/run_live_adversarial.py --case singular_distinct_color_phrase_does_not_open_single_color_prompt
```

Весь набор:

```powershell
python tests_with_key/run_live_adversarial.py
```

Остановиться после первого упавшего сценария:

```powershell
python tests_with_key/run_live_adversarial.py --stop-on-failure
```

Разрешить сценариям пройти и в режиме детерминированного fallback (использовать только для отдельной проверки fallback, не считать это живым LLM-прогоном):

```powershell
python tests_with_key/run_live_adversarial.py --allow-deterministic-only
```

Не сохранять полные поручения агентов в trace-файле:

```powershell
python tests_with_key/run_live_adversarial.py --no-trace-prompts
```

### Что именно изолировано

Каждый сценарий получает отдельный временный `schedules.json` и отдельную SQLite-базу долгосрочной памяти. Он не читает и не перезаписывает рабочие `schedules.json`, `chats.json`, `schedule_versions.json` или `agent_memory.sqlite3`. Автоматических повторов LLM-запросов нет. При ошибке прогон фиксирует сбой и продолжает со следующим сценарием (либо прекращается с `--stop-on-failure`).

Live-прогон использует Cloud.ru и **может расходовать токены**. Полный каталог — 78 реплик пользователя; отдельные реплики могут вызывать несколько специализированных моделей. Поэтому лучше сначала запускать отдельные сценарии, а полный набор — когда точечные тесты ведут себя ожидаемо. По умолчанию каждый сценарий обязан показать хотя бы один успешно завершённый вызов инструмента специализированной LLM. Если все шаги прошли только через deterministic fallback, кейс будет отмечен как FAIL — это защищает от ситуации, когда тесты зелёные, но Cloud.ru фактически не участвовал.

### Результаты live-прогона

После запуска появятся:

- `tests_with_key/reports/live_adversarial_latest.txt` — отчёт для чтения;
- `tests_with_key/reports/live_adversarial_latest.json` — подробные статусы, сообщения, сверка реальной базы с ожиданиями и статистика вызовов LLM;
- `logs/live_adversarial_trace_YYYYMMDD_HHMMSS.jsonl` — trace по каждому ходу с route, входным поручением, Function Calling, аргументами, результатом, fallback и временем выполнения.

Trace не содержит скрытые внутренние рассуждения модели. Если включена запись поручений, там будут пользовательские команды, выбранные маршруты и контекст, фактически переданный агентам. Перед отправкой мне проверь логи на личные данные, хотя секретные поля API автоматически маскируются.

Чтобы прогнать только офлайн-тесты и проверить сам каталог live-сценариев без Cloud.ru:

```powershell
python tests_with_key/run_tests.py
```

## Новая последовательность из 12 промптов

`python tests_with_key/run_prompt_sequence.py` — функциональные проверки без LLM; `python tests_with_key/run_prompt_sequence.py --live` — те же проверки с реальными вызовами и отдельной проверкой native Function Calling. См. ../PROMPT_SEQUENCE_FIX.md.
