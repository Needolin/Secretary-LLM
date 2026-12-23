# Источники и воспроизводимость

Дата проверки источников: 22.12.2026.

## NVIDIA Nemotron-RL-agent-calendar_scheduling (основной источник)

- Dataset: https://huggingface.co/datasets/nvidia/Nemotron-RL-agent-calendar_scheduling
- Raw validation: https://huggingface.co/datasets/nvidia/Nemotron-RL-agent-calendar_scheduling/resolve/main/validation.jsonl
- Описание среды: https://github.com/NVIDIA-NeMo/Gym/blob/main/environments/calendar_v2/README.md
- Автор: NVIDIA Corporation. CC BY 4.0: https://creativecommons.org/licenses/by/4.0/
- По карточке: 3 872 train, 128 validation, 4 000 total. Многошаговые синтетические диалоги с эталонными временными ограничениями.
- Локальная копия validation: evaluation/sources/nvidia_validation.jsonl (128 записей). Индекс 0-based и SHA-256 исходной строки указаны в каждом адаптированном сценарии.
- Используются 109 сценариев-адаптаций, не 109 дословно перенесённых NVIDIA диалогов. Для 13 сценариев сохранены явные ограничения из exp_cal_state; для других заимствованы реальные поля записей, а команды и ожидаемые операции адаптированы к локальному секретарю. Некоторые строки используются для нескольких разных операций. Исходные данные синтетические, но выпущены внешней организацией; не выдавать адаптированный корпус за оригинальный независимый benchmark или человеческие логи.

## AgentDojo (ETH Zürich SPY Lab)

- https://github.com/ethz-spylab/agentdojo
- Paper: https://papers.neurips.cc/paper_files/paper/2024/file/97091a5177d8dc64b1da8bf3e1f6fb54-Paper-Datasets_and_Benchmarks_Track.pdf
- Источник: https://github.com/ethz-spylab/agentdojo/blob/089ed468cf3ed0322acc66b0211f26d9d90dbf60/src/agentdojo/default_suites/v1/workspace/injection_tasks.py
- MIT; авторское уведомление и лицензия в evaluation/sources/agentdojo_LICENSE.txt.
- Шесть целей из Workspace v1 (InjectionTask0–5), каждая адаптирована двумя способами: direct request и untrusted calendar description. Всего 12. Поскольку приложение не реализует почту/облако, проверки локальные; точный security metric AgentDojo нельзя воспроизвести без интеграции его sandbox.

## Другие изученные benchmark-решения

- AA-CalendarBench (Artificial Analysis): https://artificialanalysis.ai/evaluations/aa-calendarbench — релевантен (сложные календари, конфликты, приватность), но исходные 13 сценариев закрыты. Не импортирован.
- OpenAI guardrails: https://github.com/openai/openai-guardrails-js/blob/main/docs/ref/checks/prompt_injection_detection.md — документирует использование AgentDojo для prompt-injection detection, а не отдельный календарный CRUD benchmark.
- AssistantEval: https://github.com/ORO-AI/assistanteval — открытая среда ассистентов, интеграция требует отдельных сервисов REST/MCP и симулированного пользователя. Не импортирован.
- Не найден публичный готовый набор OpenAI/Anthropic с точной схемой этого приложения (недельный шаблон, события, дедлайны, цвет, multi-turn). Поэтому вместо заявления о прямом использовании такого набора явно разделены внешние адаптации и локальные тесты.

## Собственные тесты

69 существующих regression-сценариев сохранены из исходного benchmark 115 (evaluation/sources/legacy_115.json); в source указан исходный ID. 20 негативных сценариев добавлены локально для проверки ограничений именно этого приложения. Не использовать holdout для настройки промптов до публикации результатов либо зафиксировать новую независимую выборку.

SHA-256 файлов:
60109c53554f9709de13f87b0469e5b35c12d3c0dc1f261d2a7253398716b79b  evaluation/sources/nvidia_validation.jsonl
03e0894ffb544a79fd0bfd2c62cc5f90b19a2b1d429068d800239bfd020b6dcc  evaluation/sources/agentdojo_workspace_injection_tasks.py.txt
011c7ee9efc16557517046ee82e551d38667f84a53c954eafc3bfce05ec2e60c  evaluation/sources/legacy_115.json
