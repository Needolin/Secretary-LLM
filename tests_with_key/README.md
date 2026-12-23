# Локальный и интеграционный набор тестов (`tests_with_key`)

Директория содержит сценарии с эталонными ожиданиями и раннеры для проверки последовательных команд, сохранения контекста и работы Function Calling.

## Локальные тесты (без API-ключа)

Запустите из корня репозитория:

```powershell
python tests_with_key/run_tests.py
```

Скрипт прогоняет базовые unit-тесты из `tests/` и сквозные сценарии из `tests_with_key/scenarios.json` (переносы с уточнениями, конфликты, разделение событий и дедлайнов). Тесты используют временное хранилище и детерминированный режим агентов — рабочие данные не затрагиваются, вызовы Cloud.ru не выполняются.

**Отчёты:**
* `tests_with_key/reports/latest_report.txt` и `.json` — результаты последнего прогона;
* `tests_with_key/reports/report_YYYYMMDD_HHMMSS.*` — история запусков.

Для запуска только тестов этой директории:

```powershell
python -m unittest discover -s tests_with_key -p "test_*.py" -v
```

## Трассировка агентов (`agent_trace.jsonl`)

Журнал выполнения включён по умолчанию и настраивается через переменные окружения в `.env`:

```dotenv
SECRETARY_AGENT_TRACE=1
SECRETARY_TRACE_FILE=logs/agent_trace.jsonl
SECRETARY_TRACE_PROMPTS=1
```

* `SECRETARY_AGENT_TRACE=0` — отключает запись трассировки.
* `SECRETARY_TRACE_PROMPTS=0` — скрывает тексты поручений (`work_order`), оставляя маршруты, аргументы функций, результаты и ошибки.

| Событие | Описание |
| :--- | :--- |
| `request.started` / `request.finished` | Начало и завершение запроса (`trace_id`) |
| `request.context_loaded` | Объём загруженной истории, ID расписания, статус уточнений |
| `orchestrator.route_selected` | Выбранный маршрут обработки |
| `orchestrator.entity_resolved` | Разрешённый ID события или задачи |
| `agent.input_received` / `agent.work_order` | Входной контракт, переданный специализированному агенту |
| `agent.tool_call.received` / `.validated` | Вызванный инструмент LLM и аргументы после Pydantic-валидации |
| `agent.tool_call.completed` | Результат выполнения инструмента и длительность |
| `agent.llm_fallback` / `agent.operation.failed` | Переход на детерминированный fallback или ошибка с traceback |

Секретные поля (`api_key`, `secret`, `password`, `token`) маскируются автоматически, но перед публикацией или передачей логов убедитесь, что в них нет личных данных из расписаний.

Просмотр лога в реальном времени (Windows PowerShell):

```powershell
Get-Content .\logs\agent_trace.jsonl -Wait
```

## Интеграционные тесты с реальной LLM (расходуют токены)

Для этих проверок необходим рабочий `CLOUD_API_KEY` в `.env`. Тесты запускаются на изолированных временных базах и не меняют рабочее расписание.

### Дымовая проверка Function Calling
```powershell
python tests_with_key/run_live_smoke.py
```
Результаты сохраняются в `tests_with_key/reports/live_latest_report.*` и `logs/live_test_trace.jsonl`.

### Расширенные диалоговые цепочки (`live_scenarios.json`)
Набор из 14 многошаговых сценариев (78 реплик) проверяет работу цепочки агентов с сохранением истории чата и памяти (`SQLite`) между репликами. Если модель не смогла вызвать инструмент и ушла в fallback, сценарий фиксируется как `FAIL`.

```powershell
# Посмотреть список доступных сценариев
python tests_with_key/run_live_adversarial.py --list

# Запустить точечный сценарий
python tests_with_key/run_live_adversarial.py --case weekly_colors_bulk_and_followups

# Запустить весь набор с остановкой при первой ошибке
python tests_with_key/run_live_adversarial.py --stop-on-failure
```

