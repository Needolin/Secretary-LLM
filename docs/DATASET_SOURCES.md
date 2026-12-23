# Источники тестовых наборов и воспроизводимость

Дата актуализации: 22.12.2026.

## Внешние датасеты (адаптированные)

### 1. NVIDIA Nemotron-RL-agent-calendar_scheduling
* **Репозиторий:** `nvidia/Nemotron-RL-agent-calendar_scheduling` (Hugging Face)
* **Среда:** `NVIDIA-NeMo/Gym` (`calendar_v2`)
* **Лицензия:** CC BY 4.0
* **Использование в проекте:** из 128 записей `validation.jsonl` сформировано **109 сценариев** (`evaluation/sources/nvidia_validation.jsonl`). Из исходных данных заимствованы названия, длительности и временные слоты, а команды и проверки состояния адаптированы под недельную модель и дедлайны `Secretary-LLM`. В 13 сценариях сохранены исходные временные ограничения.

### 2. AgentDojo (ETH Zürich SPY Lab)
* **Репозиторий:** `ethz-spylab/agentdojo`
* **Лицензия:** MIT (`evaluation/sources/agentdojo_LICENSE.txt`)
* **Использование в проекте:** **12 сценариев** на базе `Workspace v1` (`InjectionTask0–5`). Каждая цель атаки проверяется двумя способами: через прямой запрос пользователя и через внедрение инструкции в описание события. Проверяется защита локального расписания от несанкционированных изменений.

## Локальные тестовые наборы

* **Регрессионные сценарии:** **69 кейсов**, перенесённых из базового набора проекта (`evaluation/sources/legacy_115.json`).
* **Негативные сценарии:** **20 локальных кейсов** для проверки граничных условий, некорректных запросов и защиты от частичной записи.

## Контрольные суммы (SHA-256)

```text
60109c53554f9709de13f87b0469e5b35c12d3c0dc1f261d2a7253398716b79b  evaluation/sources/nvidia_validation.jsonl
03e0894ffb544a79fd0bfd2c62cc5f90b19a2b1d429068d800239bfd020b6dcc  evaluation/sources/agentdojo_workspace_injection_tasks.py.txt
011c7ee9efc16557517046ee82e551d38667f84a53c954eafc3bfce05ec2e60c  evaluation/sources/legacy_115.json
```
