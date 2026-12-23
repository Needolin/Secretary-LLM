# Эволюция агентной архитектуры Secretary-LLM

Реконструкция по OPTIMIZATION.md, PROMPT_SEQUENCE_FIX.md, AGENT_ARCHITECTURE.md и фактическому коду. Архив не содержит Git-историю, поэтому это последовательность задокументированных этапов, а не точная история всех коммитов.

## 1. Исходный подход: делегирование через полную схему

```mermaid
flowchart LR
 U[Пользователь] --> O[Orchestrator / LLM]
 O --> T[TaskAgent / LLM]
 O --> P[PlannerAgent / LLM]
 P --> C[ConflictAgent / LLM]
 T --> D[(JSON)]
 C --> T
 T --> E[ExplanationAgent / LLM]
 E --> U
```

Пять специализированных агентов уже существовали; TaskAgent получал широкую схему операции (legacy). Модель могла дублировать или менять аргументы. Аудит ранее зафиксировал invalid tool call count, неверные ID и смешение контекста.

## 2. Typed work order и компактные инструменты (оптимизация)

```mermaid
flowchart LR
 U[Запрос + история] --> O[Orchestrator]
 O --> A[AgentTask: instruction + scoped context + constraints]
 A --> T[TaskAgent: execute=true]
 A --> P[PlannerAgent: read-only plan]
 P --> C[ConflictAgent: deterministic verdict]
 C --> T
 T --> V[Python validation / atomic commit]
 V --> D[(JSON)]
 D --> E[ExplanationAgent: verified facts]
 E --> U
```

Python привязывает параметры к функции; LLM вызывает разрешённый инструмент, не произвольный CRUD. Проверки схемы, ID, конфликтов и записи детерминированы. Отдельные read-only запросы идут через TaskAgent.

## 3. Составные запросы и память (v2)

```mermaid
flowchart TD
 U[Пользователь] --> N[Normalize + pending action / memory]
 N --> S{Structured or compound?}
 S -->|Да| B[Typed package / read query]
 S -->|Нет| G[LangGraph: single intent LLM]
 B --> R[Router]
 G --> R
 R -->|Неясно| Q[Уточнение без записи]
 R -->|CRUD| T[TaskAgent]
 R -->|План| P[PlannerAgent]
 P --> C[ConflictAgent]
 C -->|Разрешено| T
 C -->|Конфликт| Q
 T --> D[(Schedule JSON / versions)]
 D --> E[ExplanationAgent]
 E --> U
 N <--> M[(SQLite memory)]
```

Пакеты create_items и create_tasks атомарны. Дедлайн — точечный маркер, не интервал. Поддержка произвольных смешанных CRUD-команд ограничена: часть сложных сценариев потребует уточнения или провалит тест.

## 4. Текущая конфигурация: единый выбор модели + измеряемая система

```mermaid
flowchart TD
 CFG[UI model / CLOUD_MODEL] --> R[Shared agent runtime]
 BENCH[Benchmark --model] -->|Приоритет| R
 R --> O[Orchestrator]
 R --> T[TaskAgent]
 R --> P[PlannerAgent]
 R --> C[ConflictAgent]
 R --> E[ExplanationAgent]
 O --> T
 O --> P
 P --> C
 C --> T
 T --> DB[(Isolated calendar)]
 T --> E
 O --> OBS[Trace usage]
 T --> OBS
 P --> OBS
 C --> OBS
 E --> OBS
 DB --> CHECK[State assertions]
 OBS --> SCORE[Quality / Cost / CQE]
 CHECK --> SCORE
```

Один идентификатор LLM применяется ко всем агентам; профили температуры, выборки и лимита токенов остаются индивидуальными. Порядок приоритета: явный benchmark override → единый выбор UI → CLOUD_MODEL. В текущем изменении архитектура агентов сохранена, не добавлен новый агент; исправлены конфигурация и оценка. Benchmark меняет только модель и сохраняет остальных участников системы, поэтому сравнение воспроизводимо. Пользовательские данные не участвуют.
