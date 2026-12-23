from __future__ import annotations

import json
import operator
import os
import re
import time
from datetime import datetime
from typing import Annotated, Any, Literal, TypedDict
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field

from Application.Agents.ConflictAgent.Agent import ConflictAgent
from Application.Agents.ExplanationAgent.Agent import ExplanationAgent
from Application.Agents.PlannerAgent.Agent import PlannerAgent
from Application.Agents.TaskAgent.Agent import TaskAgent
from Application.Agents.common.observability import trace_event
from Application.Database import database
from Application.Agents.OrchestratorAgent.prompts import SYSTEM_PROMPT
from Application.Agents.OrchestratorAgent.compound_commands import parse_compound_week_schedule
from Application.Agents.OrchestratorAgent.normalization import (
    extract_color,
    extract_deadline_date,
    extract_event_title,
    extract_named_weekdays,
    extract_task_title,
    extract_quoted_title,
    extract_weekday_indices,
    normalise_text,
    parse_duration_minutes,
    parse_single_time,
    parse_time_range,
)


class CommandIntent(BaseModel):
    """Структурированное намерение, которое LLM извлекает из текста."""

    model_config = ConfigDict(extra="forbid")

    intent: Literal[
        "create_task",
        "create_event",
        "list_tasks",
        "list_schedule",
        "get_task",
        "update_task",
        "delete_task",
        "plan_day",
        "check_load",
        "rebalance_schedule",
        "recolor_events",
        "clarify",
        "unknown",
    ] = Field(description="Главное намерение пользователя.")
    title: str | None = Field(default=None, description="Название задачи.")
    description: str | None = Field(default=None, description="Описание задачи.")
    deadline: str | None = Field(
        default=None,
        description="Дедлайн в формате YYYY-MM-DD. Относительные даты вычисляй от текущей даты из контекста.",
    )
    priority: Literal["low", "medium", "high"] | None = Field(
        default=None, description="Приоритет задачи: low, medium или high."
    )
    status: Literal["pending", "in_progress", "completed"] | None = Field(
        default=None, description="Статус задачи."
    )
    task_id: int | None = Field(
        default=None, ge=1,
        description="ID существующей задачи. Заполняй только если пользователь явно назвал ID.",
    )
    item_type: Literal["task", "event", "all"] | None = Field(
        default=None, description="Какие элементы показать при чтении расписания."
    )
    day_index: int | None = Field(
        default=None, ge=0, le=27,
        description="Индекс дня в периоде расписания, если пользователь явно указал день.",
    )
    start_time_in_minutes: int | None = Field(
        default=None, ge=0,
        description="Начало элемента в минутах от начала периода расписания.",
    )
    end_time_in_minutes: int | None = Field(
        default=None, ge=0,
        description="Конец элемента в минутах от начала периода расписания.",
    )
    estimated_duration_minutes: int | None = Field(
        default=None, ge=1, le=1440,
        description="Оценочная длительность задачи в минутах.",
    )
    sessions_per_week: int | None = Field(
        default=None, ge=1, le=7,
        description="Сколько раз в неделю повторять событие.",
    )
    days_of_week: list[int] | None = Field(
        default=None, description="Дни недели: 0 — понедельник, 6 — воскресенье.",
    )
    event_start_time: str | None = Field(
        default=None, description="Время начала события HH:MM.",
    )
    event_end_time: str | None = Field(
        default=None, description="Время окончания события HH:MM.",
    )
    color: str | None = Field(default=None, description="Цвет из палитры, только если пользователь явно назвал цвет.")
    event_scope: str | None = Field(default=None, description="Тематический фильтр событий для пакетного изменения, если пользователь его указал.")
    report_event_count: bool = Field(
        default=False,
        description="Нужно ли после успешного создания события сообщить число событий до и после операции.",
    )
    clarification_question: str | None = Field(
        default=None,
        description="Один короткий вопрос, если без уточнения нельзя безопасно выполнить запрос.",
    )


class OrchestratorState(TypedDict, total=False):
    command: str
    schedule_id: int | None
    schedule_meta: dict[str, Any]
    schedule_version_context: dict[str, Any]
    chat_history: list[dict[str, Any]]
    memory_context: dict[str, Any]
    schedule_snapshot: dict[str, Any]
    confirmed: bool
    intent: CommandIntent
    task_result: dict[str, Any]
    planner_result: dict[str, Any]
    conflict_result: dict[str, Any]
    explanation_result: dict[str, Any]
    agent_results: Annotated[list[dict[str, Any]], operator.add]
    status: str
    message: str
    event_context: str


class OrchestratorAgent:
    """Распознаёт намерение и управляет последовательностью специализированных агентов.

    Структурированные запросы с `action` по-прежнему напрямую передаются TaskAgent.
    Для свободного текста используется LangGraph + Cloud.ru Foundation Models.
    """

    TASK_INTENTS = {"create_task", "create_event", "list_tasks", "list_schedule", "get_task", "update_task", "delete_task", "recolor_events"}
    PLANNING_INTENTS = {"plan_day", "check_load"}
    SCHEDULE_OPTIMIZATION_INTENTS = {"rebalance_schedule"}
    WEEKDAYS = ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье")

    def __init__(
        self,
        theme_id_file: str | None = None,
        *,
        enable_agent_llms: bool = True,
    ) -> None:
        self.theme_id_file = theme_id_file
        self.enable_agent_llms = enable_agent_llms
        self.conflict_agent = ConflictAgent(theme_id_file=theme_id_file, enable_llm=enable_agent_llms)
        self.explanation_agent = ExplanationAgent(theme_id_file=theme_id_file, enable_llm=enable_agent_llms)
        self.planner_agent = PlannerAgent(theme_id_file=theme_id_file, enable_llm=enable_agent_llms)
        self.task_agent = TaskAgent(theme_id_file=theme_id_file, enable_llm=enable_agent_llms)
        self._intent_parser = None
        self._graph = None

    def refresh_model(self) -> None:
        self._intent_parser = None
        self._graph = None
        for agent in (
            self.conflict_agent, self.explanation_agent, self.planner_agent,
            self.task_agent,
        ):
            agent._llm = None

    def run(self, data: dict[str, Any]) -> dict[str, Any]:
        """Обрабатывает структурированную команду или естественный язык."""
        if not isinstance(data, dict):
            return self._result("error", "Запрос должен быть JSON-объектом.")

        if data.get("action") is not None:
            result = self.task_agent.run_with_llm(data, command="")
            return {
                **result,
                "status": "ok" if result.get("success") else "error",
                "agents_called": ["TaskAgent"],
            }

        command = data.get("command")
        if not isinstance(command, str) or not command.strip():
            return self._result(
                "error",
                "Введите команду или передайте структурированное действие в поле action.",
            )
        if len(command) > 2000:
            return self._result("error", "Команда слишком длинная: максимум 2000 символов.")

        schedule_id = self._parse_schedule_id(data.get("schedule_id"))
        if data.get("schedule_id") is not None and schedule_id is None:
            return self._result("error", "schedule_id должен быть положительным целым числом.")

        from .operation_router import dispatch_operation_plan, scope_guard
        guard = scope_guard(command)
        if guard:
            trace_event("orchestrator.route_selected", route="scope_guard")
            return self._result("unknown", guard)
        supplied_schedule = data.get("schedule") if isinstance(data.get("schedule"), dict) else {}
        supplied_memory = data.get("memory_context") if isinstance(data.get("memory_context"), dict) else {}
        # Resolve explicit start-time edits before a general task intent can
        # misclassify the event as a deadline.
        from .contextual_time import dispatch_start_update
        start_update = dispatch_start_update(self, command, schedule_id,
            self._normalise_chat_history(data.get("chat_history")), supplied_memory)
        if start_update is not None:
            return start_update
        plan_result = dispatch_operation_plan(self, command, schedule_id, supplied_schedule,
                                               self._normalise_chat_history(data.get("chat_history")), supplied_memory)
        if plan_result is not None:
            return plan_result

        distinct_colors = self._parse_distinct_color_command(command)
        if distinct_colors is not None:
            trace_event(
                "orchestrator.route_selected", route="assign_distinct_event_colors",
                requested_color_count=distinct_colors.get("requested_count"),
            )
            return self._execute_distinct_event_colors(
                schedule_id=schedule_id, command=command,
                requested_count=distinct_colors.get("requested_count"),
            )

        # Цветовая команда — отдельная операция TaskAgent. Не отправляем её в общий
        # intent-parser: перекрашивание не должно зависеть от распознавания LLM.
        recolor = self._parse_recolor_command(command)
        if recolor is not None:
            trace_event(
                "orchestrator.route_selected", route="recolor_events",
                scope=recolor.get("scope"), scope_mode=recolor.get("scope_mode"),
                color=recolor.get("color"),
            )
            return self._execute_recolor_events(
                schedule_id=schedule_id,
                command=command,
                scope=recolor.get("scope"),
                scope_mode=recolor.get("scope_mode", "related"),
                color=recolor.get("color"),
            )

        history = self._normalise_chat_history(data.get("chat_history"))
        version_context = data.get("schedule_version_context")
        memory_context = data.get("memory_context") if isinstance(data.get("memory_context"), dict) else {}
        working_state = memory_context.get("working_state") if isinstance(memory_context, dict) else None
        standalone = self._is_standalone_command(command)
        if standalone and isinstance(working_state, dict):
            # A fresh request never inherits a pending write operation.
            memory_context = {**memory_context, "working_state": None}
            working_state = None
        if isinstance(working_state, dict) and not standalone:
            previous_request = str(working_state.get("original_command", "")).strip()
            if previous_request:
                command = f"{previous_request}\nУточнение пользователя: {command.strip()}"

        trace_event(
            "orchestrator.command_received",
            command=command,
            schedule_id=schedule_id,
            llm_enabled=self.enable_agent_llms,
        )
        schedule_data = data.get("schedule") if isinstance(data.get("schedule"), dict) else {}
        # Read-only queries bypass mutation recognizers and use the authoritative
        # schedule. A read cannot become a task update or a creation follow-up.
        if self._is_read_query(command):
            read_result = self._answer_schedule_query(command, schedule_id, schedule_data, history, memory_context)
            if read_result is not None:
                return read_result
            if re.search(r"ничего не меняй|ничего не изменяй|не меняя",normalise_text(command)):
                return self._result("clarification_required","Уточните, какие сведения о расписании нужны. Ничего не изменено.")
        from .structured_requests import dispatch_structured, is_unhandled_compound_create
        structured = dispatch_structured(self, command, schedule_id, schedule_data)
        if structured is not None:
            trace_event("orchestrator.route_selected", route="structured_request", intent=structured.get("intent"), status=structured.get("status"))
            return structured
        try:
            compound_events = parse_compound_week_schedule(command)
        except ValueError as exc:
            return self._result("clarification_required", str(exc))
        if compound_events is not None:
            trace_event(
                "orchestrator.route_selected", route="create_compound_week_schedule",
                parsed_event_count=len(compound_events),
            )
            if self._schedule_meta(schedule_data).get("period", "Week") != "Week":
                return self._result(
                    "clarification_required",
                    "Составное недельное расписание можно добавить только в расписание с периодом «Неделя».",
                )
            return self._execute_compound_schedule(
                compound_events, command, schedule_id, schedule_data
            )

        if is_unhandled_compound_create(command):
            trace_event("orchestrator.route_selected", route="compound_request_needs_clarification")
            return self._result("clarification_required", "В запросе несколько независимых записей. Уточните название, день и время каждой записи (для дедлайна — дату). Ничего не сохранено.")

        pending_action = (
            working_state.get("pending_action")
            if isinstance(working_state, dict) and isinstance(working_state.get("pending_action"), dict)
            else None
        )
        pending_event_move = bool(pending_action and pending_action.get("kind") == "move_event")

        # A follow-up to an unresolved event move has priority over task updates and
        # LLM routing. This prevents an event ID from being misread as a task ID.
        if pending_event_move:
            trace_event(
                "orchestrator.route_selected", route="resume_pending_event_move",
                pending_action=pending_action,
            )
            move_request = self._preparse_event_move(
                command, schedule_data, history=history, memory_context=memory_context
            )
            if move_request is None:
                result = self._result(
                    "clarification_required",
                    "Продолжаем перенос события. Укажите точное новое время начала или новый день.",
                )
                result["pending_action"] = pending_action
                result["intent"] = {"intent": "move_event", "event_id": pending_action.get("event_id")}
                return result
            if move_request.get("clarification"):
                result = self._result("clarification_required", move_request["clarification"])
                result["pending_action"] = move_request.get("pending_action", pending_action)
                result["intent"] = move_request.get("intent", {
                    "intent": "move_event", "event_id": pending_action.get("event_id")
                })
                return result
            trace_event(
                "orchestrator.route_selected", route="resume_pending_event_move_complete",
                event_id=move_request.get("event_id"),
                target_day_index=move_request.get("target_day_index"),
                start_time_in_minutes=move_request.get("start_time_in_minutes"),
                end_time_in_minutes=move_request.get("end_time_in_minutes"),
            )
            return self._execute_event_move(schedule_id, command, move_request)

        task_update = self._preparse_task_update(
            command, schedule_data, history=history, memory_context=memory_context
        )
        if task_update is not None:
            trace_event("orchestrator.route_selected", route="update_task")
            if task_update.get("clarification"):
                return self._result("clarification_required", task_update["clarification"])
            return self._execute_task_update(
                schedule_id=schedule_id,
                command=command,
                request=task_update,
            )

        move_request = self._preparse_event_move(
            command, schedule_data, history=history, memory_context=memory_context
        )
        if move_request is not None:
            trace_event(
                "orchestrator.route_selected", route="move_event",
                event_id=move_request.get("event_id"),
                target_day_index=move_request.get("target_day_index"),
                clarification=bool(move_request.get("clarification")),
            )
            if move_request.get("clarification"):
                result = self._result("clarification_required", move_request["clarification"])
                if move_request.get("pending_action"):
                    result["pending_action"] = move_request["pending_action"]
                result["intent"] = move_request.get("intent", {
                    "intent": "move_event", "event_id": move_request.get("event_id")
                })
                return result
            return self._execute_event_move(schedule_id, command, move_request)

        if self._is_delete_all_events_command(command):
            delete_result = self.task_agent.run_with_llm({
                "action": "delete_all_events",
                "schedule_id": schedule_id,
            }, command=command)
            if not delete_result.get("success"):
                return self._result("error", delete_result.get("message", "Не удалось удалить события."))
            deleted_count = int(delete_result.get("deleted_count", 0))
            message = (
                f"Удалил {deleted_count} {self._plural_ru(deleted_count, ('событие', 'события', 'событий'))}. "
                "Дедлайны оставил без изменений."
            )
            return {
                "status": "ok",
                "success": True,
                "message": message,
                "intent": {"intent": "delete_all_events"},
                "agents_called": ["TaskAgent"],
                "task_result": delete_result,
            }

        if self._is_rebalance_schedule_command(command):
            return self._execute_schedule_rebalance(
                schedule_id=schedule_id,
                command=command.strip(),
                version_context=version_context if isinstance(version_context, dict) else {},
                schedule_meta=self._schedule_meta(schedule_data),
            )

        if self._has_pending_week_boundary_proposal(history) and self._is_confirmation(command):
            return self._confirm_week_boundary_shift(schedule_id)
        if self._has_pending_week_boundary_proposal(history) and self._is_decline(command):
            return {
                "status": "ok",
                "success": True,
                "message": "Хорошо, расписание не менял.",
                "intent": {"intent": "clarify"},
                "agents_called": [],
            }
        if self._is_week_boundary_spacing_feedback(command):
            return self._propose_week_boundary_shift(schedule_id)

        recurring_intent, event_context = self._prepare_recurring_intent(command.strip(), history)
        if recurring_intent.intent == "create_event":
            return self._execute_preparsed_intent(
                recurring_intent, command.strip(), schedule_id,
                self._schedule_meta(data.get("schedule")), version_context,
                event_context=event_context,
            )

        explicit_event = self._preparse_explicit_event_intent(command.strip())
        if explicit_event is not None:
            trace_event(
                "orchestrator.route_selected", route="create_event_deterministic",
                title=explicit_event.title, days=explicit_event.days_of_week,
                start_time=explicit_event.event_start_time,
                duration=explicit_event.estimated_duration_minutes,
            )
            return self._execute_preparsed_intent(
                explicit_event, command.strip(), schedule_id,
                self._schedule_meta(data.get("schedule")), version_context,
            )

        explicit_task = self._preparse_explicit_deadline_intent(command.strip(), self._schedule_meta(data.get("schedule")))
        if explicit_task is not None:
            trace_event(
                "orchestrator.route_selected", route="create_task_deterministic",
                title=explicit_task.title, deadline=explicit_task.deadline,
                day_index=explicit_task.day_index,
                start_time_in_minutes=explicit_task.start_time_in_minutes,
                color=explicit_task.color,
            )
            return self._execute_preparsed_intent(
                explicit_task, command.strip(), schedule_id,
                self._schedule_meta(data.get("schedule")), version_context,
            )

        if not working_state and (re.fullmatch(r"[а-я]+[.!]?", normalise_text(command).strip()) and extract_color(command) or
                                  self._has_explicit_duration(command) and not self._is_standalone_command(command) and len(command.split()) <= 3):
            return self._result("clarification_required", "Уточните, к какому событию или задаче относится эта команда.")
        try:
            trace_event("orchestrator.route_selected", route="llm_graph")
            graph = self._get_graph()
            output = graph.invoke({
                "command": command.strip(),
                "schedule_id": schedule_id,
                "schedule_meta": self._schedule_meta(data.get("schedule")),
                "schedule_version_context": version_context,
                "chat_history": history,
                "memory_context": memory_context,
                "schedule_snapshot": self._schedule_snapshot_for_context(schedule_data),
                "confirmed": data.get("confirmed") is True,
                "agent_results": [],
            })
        except RuntimeError as exc:
            return self._result("configuration_error", str(exc))
        except Exception as exc:
            print(f"[OrchestratorAgent] {type(exc).__name__}: {exc}")
            if self._is_provider_permission_error(exc):
                model_id = self._selected_model_id()
                return self._result(
                    "provider_access_error",
                    "Cloud.ru вернул HTTP 403 и отказал в доступе к выбранной модели "
                    f"«{model_id}». Проверьте, что эта модель разрешена для вашего API-ключа "
                    "и что проекту выдан доступ к ней в Foundation Models. Я не переключал "
                    "модель автоматически и не повторял команду с устаревшим контекстом.",
                )
            failed = self._result(
                "error",
                "Не удалось обработать команду через LLM. Проверьте подключение и конфигурацию; подробности есть в консоли.",
            )
            from Application.Agents.common.runtime import provider_error_info
            info = provider_error_info(exc)
            failed["retryable"] = info["retryable"] or self._is_retryable_llm_error(exc)
            if failed["retryable"]:
                failed["status"] = "provider_unavailable"
            failed["provider_error"] = info
            return failed

        parsed = output.get("intent")
        trace_event(
            "orchestrator.llm_graph_completed",
            status=output.get("status"),
            intent=parsed.model_dump(exclude_none=True) if parsed else None,
            agent_results=output.get("agent_results", []),
        )
        return {
            "status": output.get("status", "error"),
            "success": output.get("status") == "ok",
            "message": output.get("message", "Команда обработана."),
            "intent": parsed.model_dump(exclude_none=True) if parsed else None,
            "agent_results": output.get("agent_results", []),
            "agents_called": [
                item["agent"] for item in output.get("agent_results", [])
                if item.get("agent")
            ],
            "task_result": output.get("task_result"),
            "planner_result": output.get("planner_result"),
            "conflict_result": output.get("conflict_result"),
            "explanation_result": output.get("explanation_result"),
        }

    @classmethod
    def _preparse_event_move(
        cls, command: str, schedule: dict[str, Any], *,
        history: list[dict[str, Any]] | None = None,
        memory_context: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        text = normalise_text(command)
        memory_context = memory_context if isinstance(memory_context, dict) else {}
        working_state = memory_context.get("working_state")
        working_state = working_state if isinstance(working_state, dict) else {}
        pending = working_state.get("pending_action")
        pending = pending if isinstance(pending, dict) else {}
        is_pending_move = pending.get("kind") == "move_event"
        has_move_verb = bool(re.search(
            r"\b(?:перенеси|перемести|передвинь|сдвинь|отодвинь)\w*\b", text
        ))
        if not has_move_verb and not is_pending_move:
            return None
        if schedule.get("period", "Week") != "Week":
            return {"clarification": "Для переноса события сначала выберите недельное расписание."}

        events = [
            item for item in schedule.get("events", [])
            if isinstance(item, dict) and item.get("type", "event") == "event"
        ]
        candidates: list[dict[str, Any]] = []
        quoted: str | None = None

        # A pending event move carries an explicit event ID. Never reinterpret it
        # as a task ID, even if both entity types happen to use the same integer.
        pending_event_id = pending.get("event_id") if is_pending_move else None
        if is_pending_move and pending.get("candidate_ids"):
            reply = command.rsplit("Уточнение пользователя:", 1)[-1].strip()
            ids = set(pending["candidate_ids"])
            candidates = [item for item in events if int(item["id"]) in ids]
            id_match = re.search(r"\b(?:id|номер)\s*#?\s*(\d+)\b", reply, re.I)
            reply_days = cls._ordered_weekday_mentions(reply)
            if id_match:
                candidates = [item for item in candidates if int(item["id"]) == int(id_match.group(1))]
            if reply_days:
                candidates = [item for item in candidates if int(item.get("day_index", -1)) % 7 in reply_days]
            reply_time = parse_single_time(reply)
            if reply_time is not None:
                candidates = [item for item in candidates if int(item.get("start_time_in_minutes", -1)) % 1440 == reply_time]
            if not id_match and not reply_days and reply_time is None:
                words = cls._scope_tokens(reply)
                candidates = [item for item in candidates if any(
                    word in normalise_text(str(item.get("description", "")) + " " + str(item.get("title", ""))) for word in words)]
            if len(candidates) != 1:
                return {"clarification": "Уточните исходный день и время одного из перечисленных событий.", "pending_action": pending}
            # Retain the requested destination instead of treating the source day as the destination.
            command = str(pending.get("original_command") or command)
            text = normalise_text(command)
        elif pending_event_id is not None:
            candidates = [item for item in events if str(item.get("id")) == str(pending_event_id)]
            if not candidates:
                return {
                    "clarification": "Событие, которое мы переносили, больше не найдено. Обновите расписание и выберите его заново.",
                    "intent": {"intent": "move_event", "event_id": pending_event_id},
                }
        else:
            quoted = extract_event_title(command)
            if quoted:
                candidates = [
                    item for item in events
                    if normalise_text(item.get("title", "")) == normalise_text(quoted)
                ]
            else:
                for item in events:
                    title = normalise_text(item.get("title", ""))
                    if title and title in text:
                        candidates.append(item)
                if not candidates:
                    def stem(token: str) -> str:
                        suffixes = (
                            "иями", "ями", "ами", "ого", "ему", "ому", "ыми", "ими",
                            "аться", "яться", "ение", "ения", "ией", "ов", "ев", "ей",
                            "ой", "ая", "яя", "ое", "ее", "ый", "ий", "ую", "юю",
                            "ом", "ем", "а", "я", "ы", "и", "у", "ю", "е", "о", "ь",
                        )
                        for suffix in suffixes:
                            if token.endswith(suffix) and len(token) - len(suffix) >= 3:
                                return token[:-len(suffix)]
                        return token

                    command_words = {
                        stem(word) for word in re.findall(r"[а-яa-z0-9]{3,}", text)
                    }
                    ranked = []
                    for item in events:
                        title_words = {
                            stem(word) for word in re.findall(
                                r"[а-яa-z0-9]{3,}", normalise_text(item.get("title", ""))
                            )
                        }
                        if title_words and title_words.issubset(command_words):
                            ranked.append(item)
                    candidates = ranked

        uses_reference = bool(re.search(
            r"\b(?:это|этот|эту|этой|этого|его|ее|её|последн\w*|только\s+что\s+добавленн?\w*)\b", text
        ))
        if not candidates and not is_pending_move and uses_reference:
            resolved_id, resolved_title, ambiguous = cls._resolve_recent_event_reference(
                history or [], memory_context
            )
            if ambiguous:
                return {
                    "clarification": "В последнем действии было несколько событий. Уточните название события и, при необходимости, день недели."
                }
            if resolved_id is not None:
                candidates = [item for item in events if int(item.get("id", -1)) == resolved_id]
            elif resolved_title:
                candidates = [
                    item for item in events
                    if normalise_text(item.get("title", "")) == normalise_text(resolved_title)
                ]

        day_mentions = cls._ordered_weekday_mentions(text)
        delta_hint = cls._time_shift_minutes(text)
        time_range = parse_time_range(command)
        source_day = day_mentions[0] if len(day_mentions) >= 2 else None
        target_day = day_mentions[-1] if day_mentions else None
        from Application.Agents.OrchestratorAgent.normalization import WEEKDAY_ALIASES
        day_alias_pattern = "|".join(
            re.escape(value) for value in sorted(WEEKDAY_ALIASES, key=len, reverse=True)
        )
        has_explicit_target_day = bool(re.search(rf"\bна\s+(?:{day_alias_pattern})\b", text))
        if (
            not is_pending_move and len(day_mentions) == 1
            and (delta_hint is not None or time_range is not None)
            and re.search(r"\b(?:в|по)\s+", text)
            and not has_explicit_target_day
        ):
            source_day = target_day = day_mentions[0]

        if source_day is not None and not is_pending_move:
            candidates = [
                item for item in candidates
                if int(item.get("day_index", -1)) % 7 == source_day
            ]

        if not candidates:
            return {"clarification": "Не нашёл событие, которое нужно перенести. Укажите его точное название, день или текущее время."}
        if len(candidates) > 1 and uses_reference and not is_pending_move:
            focus_id, _, ambiguous = cls._resolve_recent_event_reference(history or [], memory_context)
            focused = [item for item in candidates if item.get("id") == focus_id] if not ambiguous and focus_id is not None else []
            if len(focused) == 1:
                candidates = focused
        if len(candidates) > 1:
            labels = []
            for item in candidates[:5]:
                day = int(item.get("day_index", 0)) % 7
                start = int(item.get("start_time_in_minutes", 0)) % 1440
                labels.append(
                    f"«{item.get('title')}» — {cls.WEEKDAYS[day]}, {start // 60:02d}:{start % 60:02d}"
                )
            return {
                "clarification": "Нашёл несколько подходящих событий: " + "; ".join(labels) + ". Уточните, какое именно перенести.",
                "pending_action": {"kind": "move_event", "candidate_ids": [int(x["id"]) for x in candidates],
                                   "target_day_index": target_day, "original_command": command},
                "intent": {"intent": "move_event"},
            }

        item = candidates[0]
        trace_event(
            "orchestrator.entity_resolved",
            entity_type="event", entity_id=item.get("id"), title=item.get("title"),
            resolution="pending_action_id" if is_pending_move else ("title_or_reference"),
        )
        old_day = int(item.get("day_index", 0)) % 7
        old_start = int(item.get("start_time_in_minutes", old_day * 1440))
        old_end = int(item.get("end_time_in_minutes", old_start + 60))
        duration = old_end - old_start
        if duration <= 0:
            return {"clarification": "У события некорректная длительность. Исправьте его время перед переносом."}

        if is_pending_move:
            target_day = int(pending.get("target_day_index") if pending.get("target_day_index") is not None else (target_day if target_day is not None else old_day))
        elif target_day is None:
            target_day = old_day

        if time_range:
            range_count = len(re.findall(
                r"\b\d{1,2}(?::\d{2}|\s+\d{2})?\s*(?:до|[-–—])\s*\d{1,2}", text
            ))
            if range_count > 1:
                return {"clarification": "В команде несколько временных интервалов. Укажите один новый интервал для переноса."}
            new_start = target_day * 1440 + int(time_range[0])
            new_end = target_day * 1440 + int(time_range[1])
        else:
            delta = cls._time_shift_minutes(text)
            explicit_minute = parse_single_time(command)
            if explicit_minute is not None:
                new_start = target_day * 1440 + explicit_minute
                new_end = new_start + duration
            elif delta is not None:
                new_start = target_day * 1440 + (old_start % 1440) + delta
                new_end = new_start + duration
            else:
                # "вечером", "на вечер", "утром" describe a broad period, not
                # a clock time. Do not silently retain 10:00 or invent an hour.
                vague_period = re.search(
                    r"\b(?:утр\w*|днем|днём|дня|вечер\w*|ноч\w*)\b", text
                )
                if vague_period:
                    pending_state = {
                        "kind": "move_event",
                        "event_id": int(item["id"]),
                        "title": str(item.get("title", "Событие")),
                        "target_day_index": int(target_day),
                        "expected_day_index": old_day,
                        "expected_start_time_in_minutes": old_start,
                        "expected_end_time_in_minutes": old_end,
                        "duration_minutes": duration,
                    }
                    day_name = cls.WEEKDAYS[int(target_day)]
                    trace_event(
                        "orchestrator.clarification_required",
                        intent="move_event", reason="vague_day_period_without_clock_time",
                        event_id=int(item["id"]), target_day_index=int(target_day),
                        duration_minutes=duration,
                    )
                    return {
                        "clarification": (
                            f"На какое точное время перенести «{item.get('title', 'Событие')}» "
                            f"в {day_name}? Длительность {duration // 60} ч "
                            f"{duration % 60} мин сохраню. Например: «в 18:00 начало, длительность та же»."
                        ),
                        "pending_action": pending_state,
                        "intent": {"intent": "move_event", "event_id": int(item["id"])},
                        "event_id": int(item["id"]),
                    }
                elif len(day_mentions) >= 1 or is_pending_move:
                    # A day-only move preserves the exact original clock time.
                    new_start = target_day * 1440 + (old_start % 1440)
                    new_end = new_start + duration
                else:
                    return {"clarification": "Укажите новый день или время переноса."}

        if not (0 <= new_start < new_end <= (target_day + 1) * 1440):
            return {"clarification": "Новый временной интервал выходит за границы дня. Укажите корректное время."}

        # If a user changed an event manually while answering the clarification,
        # do not apply a move based on a stale snapshot.
        if is_pending_move:
            expected = (
                pending.get("expected_day_index"),
                pending.get("expected_start_time_in_minutes"),
                pending.get("expected_end_time_in_minutes"),
            )
            actual = (old_day, old_start, old_end)
            if all(value is not None for value in expected) and tuple(map(int, expected)) != actual:
                return {
                    "clarification": "Пока мы уточняли время, событие изменилось. Ничего не перенёс; проверьте его текущее положение и повторите команду.",
                    "intent": {"intent": "move_event", "event_id": int(item["id"])},
                }

        return {
            "event_id": int(item["id"]),
            "target_day_index": int(target_day),
            "start_time_in_minutes": int(new_start),
            "end_time_in_minutes": int(new_end),
            "title": item.get("title", "Событие"),
            "old_day_index": old_day,
            "old_start_time_in_minutes": old_start,
            "old_end_time_in_minutes": old_end,
        }

    @staticmethod
    def _resolve_recent_event_reference(
        history: list[dict[str, Any]], memory_context: dict[str, Any]
    ) -> tuple[int | None, str | None, bool]:
        """Resolve pronouns from the latest relevant schedule mutation, not the latest chat turn."""
        episodes = [
            item for item in (memory_context.get("recent_episodes", []) + memory_context.get("relevant_episodes", []))
            if isinstance(item, dict)
        ]
        latest_schedule_mutation = memory_context.get("latest_schedule_mutation")
        if isinstance(latest_schedule_mutation, dict):
            episodes.append(latest_schedule_mutation)
        selected_id = memory_context.get("schedule_id")
        if selected_id is not None:
            episodes = [item for item in episodes if item.get("schedule_id", selected_id) == selected_id]
        unique = {int(item.get("id", index)): item for index, item in enumerate(episodes)}
        if unique:
            # Read-only turns (for example, "show my schedule") do not replace
            # the last event the user was discussing. A newer write does.
            for latest in sorted(unique.values(), key=lambda item: int(item.get("id", 0)), reverse=True):
                intent = latest.get("intent") if isinstance(latest.get("intent"), dict) else {}
                intent_name = str(intent.get("intent", ""))
                status = str(latest.get("status", ""))
                changed = int(latest.get("changed_count", 0) or 0)

                if intent_name in {"create_task", "update_task", "delete_task"} and changed > 0:
                    # A newer task mutation is a referent boundary too; don't
                    # accidentally move an older calendar event instead.
                    return None, None, False

                if intent_name == "move_event":
                    event_id = intent.get("event_id")
                    if event_id is not None:
                        # A failed move leaves the same event in place, so the
                        # explicit ID remains a safe target for a corrected follow-up.
                        return int(event_id), None, False
                    if changed > 0:
                        return None, None, True
                    continue

                if intent_name == "create_event":
                    if status == "ok" and intent.get("title") and changed <= 1:
                        return int(intent["event_id"]) if intent.get("event_id") is not None else None, str(intent["title"]), False
                    if changed > 1:
                        return None, None, True
                    if changed > 0 or status != "ok":
                        return None, None, True
                    continue

                if intent_name == "create_multiple_events":
                    # Even an idempotent batch can refer to several existing
                    # records, so never select one of them implicitly.
                    if status != "ok" or changed > 0:
                        return None, None, True
                    continue

                if intent_name == "update_event" and intent.get("event_id") and status=="ok":
                    return int(intent["event_id"]), None, False
                if intent_name == "atomic_plan" and changed > 0:
                    return None,None,True
                if intent_name in {
                    "delete_event", "delete_all_events", "rebalance_schedule",
                    "replace_recurring_events", "update_event",
                }:
                    if changed > 0 or status != "ok":
                        return None, None, True
                    continue

            # No event mutation was found in the retained memory window.
            return None, None, False

        # Legacy fallback for installations where episode metadata has not yet
        # been backfilled. Skip read-only assistant turns, but never guess among
        # several titles from the most recent event-changing response.
        for message in reversed(history):
            if message.get("role") != "assistant":
                continue
            content = str(message.get("content", "")).casefold().replace("ё", "е")
            if re.search(r"\b(?:добавил|создал|перенес\w*)\b", content):
                titles = list(dict.fromkeys(re.findall(r"[«\"]([^»\"]{1,100})[»\"]", content)))
                if len(titles) == 1:
                    return None, titles[0], False
                return None, None, len(titles) > 1
            if re.search(r"\b(?:удалил|перераспределил|изменил)\b", content):
                return None, None, True
        return None, None, False

    @staticmethod
    def _ordered_weekday_mentions(text: str) -> list[int]:
        from Application.Agents.OrchestratorAgent.normalization import WEEKDAY_ALIASES
        pattern = re.compile(
            r"(?<![а-яa-z0-9])(" + "|".join(
                re.escape(value) for value in sorted(WEEKDAY_ALIASES, key=len, reverse=True)
            ) + r")(?![а-яa-z0-9])"
        )
        return [WEEKDAY_ALIASES[normalise_text(match.group(1))] for match in pattern.finditer(text)]

    @staticmethod
    def _time_shift_minutes(text: str) -> int | None:
        value = normalise_text(text)
        minutes = None
        if re.search(r"полчаса", value):
            minutes = 30
        else:
            match = re.search(r"на\s+(\d{1,3})\s*(?:минут|мин)\b", value)
            if match:
                minutes = int(match.group(1))
            else:
                match = re.search(r"на\s+(\d+(?:[.,]5)?)\s*(?:час|часа|часов|ч)\b", value)
                if match:
                    minutes = round(float(match.group(1).replace(",", ".")) * 60)
                elif re.search(r"на\s+час\b", value):
                    minutes = 60
        if minutes is None:
            return None
        if re.search(r"\b(?:раньше|назад|до этого)\b", value):
            return -minutes
        if re.search(r"\b(?:позже|вперед|вперёд)\b", value):
            return minutes
        return None

    def _execute_event_move(
        self,
        schedule_id: int | None,
        command: str,
        request: dict[str, Any],
    ) -> dict[str, Any]:
        if schedule_id is None:
            return self._result("clarification_required", "Сначала выберите расписание.")

        traces: list[dict[str, Any]] = []
        trace_event(
            "agent.dispatch", agent="TaskAgent", action="get_before_move",
            schedule_id=schedule_id, event_id=request.get("event_id"),
        )
        read_result = self.task_agent.run_with_llm({
            "action": "get", "schedule_id": schedule_id, "item_type": "event",
        }, command=command)
        trace_event(
            "agent.result", agent="TaskAgent", action="get_before_move",
            success=bool(read_result.get("success")), item_count=len(read_result.get("items", [])),
            error=read_result.get("message") if not read_result.get("success") else None,
        )
        traces.append({"agent": "TaskAgent", "action": "get_before_move",
                       "status": "ok" if read_result.get("success") else "error"})
        if not read_result.get("success"):
            return {
                "status": "error", "success": False,
                "message": read_result.get("message", "Не удалось прочитать текущее расписание. Перенос не выполнен."),
                "intent": {"intent": "move_event", "event_id": request["event_id"]},
                "agents_called": [item["agent"] for item in traces], "agent_results": traces,
                "task_result": read_result,
            }

        event_id = int(request["event_id"])
        current = next((
            item for item in read_result.get("events", [])
            if int(item.get("id", -1)) == event_id
        ), None)
        if current is None:
            return self._result("clarification_required", "Это событие уже отсутствует в расписании. Обновите расписание и повторите перенос.")

        current_day = int(current.get("day_index", 0)) % 7
        current_start = int(current.get("start_time_in_minutes", current_day * 1440))
        current_end = int(current.get("end_time_in_minutes", current_start + 60))
        if (
            current_day != int(request["old_day_index"])
            or current_start != int(request["old_start_time_in_minutes"])
            or current_end != int(request["old_end_time_in_minutes"])
        ):
            return self._result(
                "clarification_required",
                "Событие уже изменилось после последнего показа расписания. Я ничего не переносил; обновите расписание и повторите команду.",
            )

        proposal = {
            "title": current.get("title", "Событие"),
            "day_index": int(request["target_day_index"]),
            "start_time_in_minutes": int(request["start_time_in_minutes"]),
            "end_time_in_minutes": int(request["end_time_in_minutes"]),
            "duration_minutes": int(request["end_time_in_minutes"]) - int(request["start_time_in_minutes"]),
        }
        trace_event(
            "agent.dispatch", agent="ConflictAgent", action="audit_event_move",
            proposal=proposal, excluded_event_id=event_id,
        )
        conflict_result = self.conflict_agent.run_with_llm({
            "schedule": {"period": "Week"},
            "items": [item for item in read_result.get("items", []) if int(item.get("id", -1)) != event_id],
            "planner_result": {"event_creations": [proposal]},
        }, command=command)
        trace_event(
            "agent.result", agent="ConflictAgent", action="audit_event_move",
            is_valid=bool(conflict_result.get("is_valid")),
            conflicts=conflict_result.get("conflicts", []),
        )
        traces.append({"agent": "ConflictAgent", "action": "audit_event_move",
                       "status": conflict_result.get("status", "error"),
                       "llm_used": conflict_result.get("llm_used", False)})
        if not conflict_result.get("is_valid"):
            explanation = self.explanation_agent.run_with_llm({
                "intent": "move_event", "schedule": {"period": "Week"},
                "conflict_result": conflict_result,
            }, command=command)
            traces.append({"agent": "ExplanationAgent", "action": "explain_rejected_move",
                           "status": explanation.get("status", "error"),
                           "llm_used": explanation.get("llm_used", False)})
            return {
                "status": "error", "success": False, "message": explanation.get("message", "Перенос отменён: есть пересечение."),
                "intent": {"intent": "move_event", "event_id": event_id},
                "agents_called": [item["agent"] for item in traces], "agent_results": traces,
                "conflict_result": conflict_result, "explanation_result": explanation,
            }

        payload = {
            "action": "move_event", "schedule_id": schedule_id, "event_id": event_id,
            "target_day_index": proposal["day_index"],
            "start_time_in_minutes": proposal["start_time_in_minutes"],
            "end_time_in_minutes": proposal["end_time_in_minutes"],
        }
        trace_event("agent.dispatch", agent="TaskAgent", action="move_event", arguments=payload)
        write_result = self.task_agent.run_with_llm(payload, command=command)
        trace_event(
            "agent.result", agent="TaskAgent", action="move_event",
            success=bool(write_result.get("success")), result=write_result.get("event"),
            error=write_result.get("message") if not write_result.get("success") else None,
        )
        traces.append({"agent": "TaskAgent", "action": "move_event",
                       "status": "ok" if write_result.get("success") else "error",
                       "llm_used": write_result.get("llm_used", False),
                       "fallback": write_result.get("fallback")})
        trace_event("agent.dispatch", agent="ExplanationAgent", action="explain_event_move")
        explanation = self.explanation_agent.run_with_llm({
            "intent": "move_event", "schedule": {"period": "Week"},
            "operation_result": write_result,
        }, command=command)
        trace_event(
            "agent.result", agent="ExplanationAgent", action="explain_event_move",
            status=explanation.get("status"), llm_used=explanation.get("llm_used", False),
            message=explanation.get("message"),
        )
        traces.append({"agent": "ExplanationAgent", "action": "explain_event_move",
                       "status": explanation.get("status", "error"),
                       "llm_used": explanation.get("llm_used", False)})
        success = bool(write_result.get("success"))
        return {
            "status": "ok" if success else "error", "success": success,
            "message": explanation.get("message", write_result.get("message", "Перенос не выполнен.")),
            "intent": {"intent": "move_event", "event_id": event_id},
            "agents_called": [item["agent"] for item in traces], "agent_results": traces,
            "task_result": write_result, "conflict_result": conflict_result,
            "explanation_result": explanation,
        }

    def _execute_compound_schedule(
        self,
        events: list[dict[str, Any]],
        command: str,
        schedule_id: int | None,
        schedule: dict[str, Any],
    ) -> dict[str, Any]:
        """Creates a compound batch only after a fresh read and independent conflict audit."""
        return self._execute_event_batch(
            events=events,
            command=command,
            schedule_id=schedule_id,
            schedule_meta=schedule,
            intent={"intent": "create_multiple_events", "count": len(events)},
        )

    def _execute_event_batch(
        self,
        *,
        events: list[dict[str, Any]],
        command: str,
        schedule_id: int | None,
        schedule_meta: dict[str, Any],
        intent: dict[str, Any],
        replace_title: str | None = None,
        replace_titles: list[str] | None = None,
        report_event_count: bool = False,
        tasks: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Read -> audit -> atomic write -> explain. The DB write remains the final guard."""
        if schedule_id is None:
            return self._result("clarification_required", "Сначала выберите расписание.")
        if not events:
            return self._result("clarification_required", "Не удалось выделить события. Уточните дни и интервалы.")

        traces: list[dict[str, Any]] = []
        read_result = self.task_agent.run_with_llm({
            "action": "get", "schedule_id": schedule_id, "item_type": "all",
        }, command=command)
        traces.append({"agent": "TaskAgent", "action": "get_before_event_write",
                       "status": "ok" if read_result.get("success") else "error"})
        if not read_result.get("success"):
            return {
                "status": "error", "success": False,
                "message": read_result.get("message", "Не удалось прочитать текущее расписание. Ничего не изменено."),
                "intent": intent, "agents_called": [item["agent"] for item in traces],
                "agent_results": traces, "task_result": read_result,
            }

        current_items = read_result.get("items", [])
        replace_set = {str(value).strip().casefold() for value in [replace_title, *(replace_titles or [])] if value and str(value).strip()}
        conflict_items = []
        for item in current_items:
            is_replace_target = (
                item.get("type", "event") == "event"
                and str(item.get("title", "")).strip().casefold() in replace_set
                and "повторяется каждую неделю" in str(item.get("description", "")).casefold()
            )
            if not is_replace_target:
                conflict_items.append(item)

        def signature(item: dict[str, Any]) -> tuple[str, int, int, int]:
            return (
                str(item.get("title", "")).strip().casefold(),
                int(item.get("day_index", -1)),
                int(item.get("start_time_in_minutes", -1)),
                int(item.get("end_time_in_minutes", -1)),
            )

        occupied_signatures = {
            signature(item) for item in conflict_items
            if item.get("type", "event") == "event"
            and item.get("start_time_in_minutes") is not None
            and item.get("end_time_in_minutes") is not None
        }
        proposed_for_audit: list[dict[str, Any]] = []
        seen_proposals: set[tuple[str, int, int, int]] = set()
        for item in events:
            item_signature = signature(item)
            # Exact repeats are idempotent and should not be reported as overlaps.
            if item_signature in occupied_signatures or item_signature in seen_proposals:
                continue
            seen_proposals.add(item_signature)
            proposed_for_audit.append(item)

        conflict_result = self.conflict_agent.run_with_llm({
            "schedule": {"period": schedule_meta.get("period", "Week")},
            "items": conflict_items,
            "planner_result": {"event_creations": proposed_for_audit},
        }, command=command)
        traces.append({"agent": "ConflictAgent", "action": "audit_event_batch",
                       "status": conflict_result.get("status", "error"),
                       "llm_used": conflict_result.get("llm_used", False)})

        if not conflict_result.get("is_valid"):
            explanation = self.explanation_agent.run_with_llm({
                "intent": "create_events",
                "schedule": schedule_meta,
                "conflict_result": conflict_result,
            }, command=command)
            traces.append({"agent": "ExplanationAgent", "action": "explain_rejected_batch",
                           "status": explanation.get("status", "error"),
                           "llm_used": explanation.get("llm_used", False)})
            return {
                "status": "error", "success": False,
                "message": explanation.get("message", "Обнаружено пересечение. Ничего не добавлено."),
                "intent": intent, "agents_called": [item["agent"] for item in traces],
                "agent_results": traces, "conflict_result": conflict_result,
                "explanation_result": explanation,
                "planner_result": {"event_creations": events},
            }

        payload: dict[str, Any] = {
            "action": "replace_recurring_events" if replace_title else "create_events",
            "schedule_id": schedule_id,
            "events": events,
        }
        if tasks:
            payload["action"] = "create_items"
            payload["tasks"] = tasks
        if replace_title:
            payload["replace_title"] = replace_title
            if replace_titles:
                payload["replace_titles"] = replace_titles

        write_result = self.task_agent.run_with_llm(payload, command=command)
        traces.append({"agent": "TaskAgent", "action": payload["action"],
                       "status": "ok" if write_result.get("success") else "error",
                       "llm_used": write_result.get("llm_used", False),
                       "fallback": write_result.get("fallback")})
        count_facts: dict[str, int] | None = None
        if success := bool(write_result.get("success")):
            if report_event_count:
                after_read = self.task_agent.run_with_llm({
                    "action": "get", "schedule_id": schedule_id, "item_type": "event",
                }, command=command)
                if after_read.get("success"):
                    before_count = sum(1 for item in current_items if item.get("type", "event") == "event")
                    after_count = len(after_read.get("events", []))
                    count_facts = {
                        "before_event_count": before_count,
                        "after_event_count": after_count,
                        "created_count": len(write_result.get("events", [])),
                    }
                    traces.append({"agent": "TaskAgent", "action": "read_after_event_write", "status": "ok"})
                else:
                    traces.append({"agent": "TaskAgent", "action": "read_after_event_write", "status": "error"})

        explanation_payload = {
            "intent": "create_events",
            "schedule": schedule_meta,
            "operation_result": write_result,
            "requested_output": "Сообщить количество событий до и после создания." if report_event_count else None,
            "facts": count_facts,
        }
        explanation = self.explanation_agent.run_with_llm(explanation_payload, command=command)
        if success and count_facts:
            explanation_message = str(explanation.get("message", write_result.get("message", "События добавлены.")))
            explanation_message += (
                f" До добавления было {count_facts['before_event_count']} "
                f"{self._plural_ru(count_facts['before_event_count'], ('событие', 'события', 'событий'))}; "
                f"после добавления стало {count_facts['after_event_count']}."
            )
            explanation = {**explanation, "message": explanation_message, "facts": count_facts}
        traces.append({"agent": "ExplanationAgent", "action": "explain_event_write",
                       "status": explanation.get("status", "error"),
                       "llm_used": explanation.get("llm_used", False)})

        success = bool(write_result.get("success"))
        if success and intent.get("intent") == "create_event" and len(write_result.get("events", [])) == 1:
            created = write_result["events"][0]
            if created.get("id") is not None:
                intent = {**intent, "event_id": int(created["id"]), "title": created.get("title", intent.get("title"))}
        if success and tasks:
            explanation = {**explanation, "message": str(explanation.get("message", "")).replace(" Это события с временем, а не дедлайны.", "") + " Дедлайны: " + "; ".join(f"«{t['title']}» — {t['deadline']}" for t in write_result.get("tasks", [])) + "."}
        return {
            "status": "ok" if success else "error",
            "success": success,
            "message": explanation.get("message", write_result.get("message", "Операция не выполнена.")),
            "intent": intent,
            "agents_called": [item["agent"] for item in traces],
            "agent_results": traces,
            "task_result": write_result,
            "planner_result": {"event_creations": events},
            "conflict_result": conflict_result,
            "explanation_result": explanation,
        }

    def _execute_preparsed_intent(
        self,
        intent: CommandIntent,
        command: str,
        schedule_id: int | None,
        schedule_meta: dict[str, Any],
        version_context: dict[str, Any] | None,
        *,
        event_context: str | None = None,
    ) -> dict[str, Any]:
        if intent.intent == "create_event":
            try:
                events = self._build_event_records(
                    intent, event_context or command, schedule_meta
                )
            except ValueError as exc:
                return self._result("clarification_required", str(exc))
            replace_title = intent.title or "Событие" if intent.sessions_per_week is not None else None
            replace_titles = ["Событие"] if replace_title and replace_title.casefold() == "тренировка" else None
            result = self._execute_event_batch(
                events=events, command=command, schedule_id=schedule_id,
                schedule_meta=schedule_meta,
                intent=intent.model_dump(exclude_none=True),
                replace_title=replace_title, replace_titles=replace_titles,
                report_event_count=bool(intent.report_event_count),
            )
            return result

        state: OrchestratorState = {
            "command": command,
            "event_context": event_context or command,
            "schedule_id": schedule_id,
            "schedule_meta": schedule_meta,
            "schedule_version_context": version_context,
            "intent": intent,
            "agent_results": [],
        }
        operation = self._run_task_operation(state)
        intent_payload = intent.model_dump(exclude_none=True)
        if intent.intent == "create_task":
            created_task = (operation.get("task_result") or {}).get("task", {})
            if created_task.get("id") is not None:
                # Persist the real item ID in the episode so later pronouns can
                # resolve to this task instead of searching ordinary events.
                intent_payload["task_id"] = int(created_task["id"])
        traces = [
            {"step": "intent_recognition", "intent": intent.intent, "source": "deterministic_normalizer"},
            *operation.get("agent_results", []),
        ]
        return {
            "status": operation.get("status", "error"),
            "success": operation.get("status") == "ok",
            "message": operation.get("message", "Не удалось выполнить команду."),
            "intent": intent_payload,
            "missing_fields": operation.get("missing_fields", []),
            "agent_results": traces,
            "agents_called": [item["agent"] for item in traces if item.get("agent")],
            "task_result": operation.get("task_result"),
            "planner_result": None,
            "conflict_result": None,
            "explanation_result": None,
        }

    @classmethod
    def _preparse_explicit_event_intent(cls, command: str) -> CommandIntent | None:
        text = normalise_text(command)
        if not re.search(r"\b(?:создай|создать|добавь|добавить|запланируй|запланировать)\b", text):
            return None
        if not re.search(r"\b(?:событие|мероприятие)\b", text):
            return None
        days = extract_weekday_indices(text)
        has_time = parse_time_range(text) is not None or parse_single_time(text) is not None
        if not days or not has_time:
            return None
        title = extract_event_title(command)
        if not title:
            # Inflected activity names such as «тренировки» are often missed by
            # the strict title extractor. Use the existing deterministic activity
            # vocabulary before falling back to the LLM.
            inferred_title = cls._event_title_from_command(command)
            if inferred_title != "Событие":
                title = inferred_title
        if not title:
            return None
        if not extract_quoted_title(command):
            title = {"чтения": "Чтение", "тренировки": "Тренировка", "учебы": "Учёба"}.get(normalise_text(title), title)
        color = extract_color(text)
        return CommandIntent(
            intent="create_event",
            title=title,
            sessions_per_week=len(days),
            days_of_week=days,
            event_start_time=None,
            estimated_duration_minutes=parse_duration_minutes(text) if parse_time_range(text) is None else None,
            color=color,
            report_event_count=cls._requests_event_count(command),
        )

    def _preparse_explicit_deadline_intent(
        self, command: str, schedule_meta: dict[str, Any]
    ) -> CommandIntent | None:
        text = normalise_text(command)
        is_deadline_command = bool(re.search(
            r"\b(?:дедлайн|задач[ауи]?|срок|сдать|сдача)\b", text
        ))
        has_create_verb = bool(re.search(
            r"\b(?:создай|создать|добавь|добавить|поставь|поставить|запиши|записать)\b", text
        ))
        if not is_deadline_command or not has_create_verb:
            return None
        now = self._local_now()
        due_date = extract_deadline_date(text, now)
        title = extract_task_title(command) or self._extract_task_title_from_followup(command)
        if due_date is None:
            return None
        time_minute = parse_single_time(text)
        period = schedule_meta.get("period", "Week") if isinstance(schedule_meta, dict) else "Week"
        if period == "Day":
            day_index = 0
        elif period == "Month":
            day_index = min(due_date.day - 1, 27)
        else:
            day_index = due_date.weekday()
        return CommandIntent(
            intent="create_task",
            title=title,
            deadline=due_date.isoformat(),
            day_index=day_index,
            start_time_in_minutes=(day_index * 1440 + time_minute) if time_minute is not None else None,
            color=extract_color(text),
        )

    @staticmethod
    def _extract_task_title_from_followup(command: str) -> str | None:
        """Use a plain reply as the missing task title in a pending clarification."""
        match = re.search(
            r"Уточнение пользователя:\s*(.+)$",
            str(command or ""),
            flags=re.IGNORECASE | re.DOTALL,
        )
        if not match:
            return None
        candidate = re.sub(r"\s+", " ", match.group(1)).strip()
        candidate = re.sub(
            r"^(?:название(?: задачи| дедлайна)?|назови(?: задачу| дедлайн)?|"
            r"это будет|задача будет)\s*[:—-]?\s*",
            "",
            candidate,
            flags=re.IGNORECASE,
        )
        quoted = extract_quoted_title(candidate)
        title = quoted or candidate.strip(" \t\n\r,.;:—-«»\"'")
        if not title or len(title) > 160:
            return None
        return title

    @classmethod
    def _resolve_recent_task_reference(
        cls,
        history: list[dict[str, Any]],
        memory_context: dict[str, Any],
        schedule: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, bool]:
        """Resolve "его" to the latest task mutation, never to an ordinary event."""
        tasks = [
            item for item in schedule.get("events", [])
            if isinstance(item, dict) and item.get("type") == "task"
        ]
        episodes = [
            item for item in (
                memory_context.get("recent_episodes", [])
                + memory_context.get("relevant_episodes", [])
            )
            if isinstance(item, dict)
        ]
        latest = memory_context.get("latest_schedule_mutation")
        if isinstance(latest, dict):
            episodes.append(latest)
        selected_id = memory_context.get("schedule_id")
        if selected_id is not None:
            episodes = [item for item in episodes if item.get("schedule_id", selected_id) == selected_id]
        unique = {int(item.get("id", index)): item for index, item in enumerate(episodes)}

        if unique:
            for episode in sorted(unique.values(), key=lambda item: int(item.get("id", 0)), reverse=True):
                intent = episode.get("intent") if isinstance(episode.get("intent"), dict) else {}
                name = str(intent.get("intent", ""))
                changed = int(episode.get("changed_count", 0) or 0)
                status = str(episode.get("status", ""))

                if name in {"create_task", "update_task"}:
                    if status != "ok" or changed <= 0:
                        continue
                    task_id = intent.get("task_id")
                    if task_id is not None:
                        match = next(
                            (item for item in tasks if str(item.get("id")) == str(task_id)),
                            None,
                        )
                        return match, match is None
                    title = str(intent.get("title") or "").strip()
                    if title:
                        matches = [
                            item for item in tasks
                            if normalise_text(item.get("title", "")) == normalise_text(title)
                        ]
                        if len(matches) == 1:
                            return matches[0], False
                        if len(matches) > 1:
                            return None, True
                    return None, True

                if name in {
                    "create_event", "create_multiple_events", "move_event", "delete_event",
                    "delete_all_events", "rebalance_schedule", "update_event",
                    "replace_recurring_events", "delete_task", "atomic_plan",
                } and (changed > 0 or status != "ok"):
                    return None, False

            return None, False

        # Compatibility with older chat histories that predate task IDs in memory.
        for message in reversed(history):
            if message.get("role") != "assistant":
                continue
            content = str(message.get("content", ""))
            match = re.search(
                r"(?:добавил|создал|обновил)\s+задачу\s+[«\"]([^»\"]{1,160})[»\"]",
                content,
                re.IGNORECASE,
            )
            if match:
                matches = [
                    item for item in tasks
                    if normalise_text(item.get("title", "")) == normalise_text(match.group(1))
                ]
                if len(matches) == 1:
                    return matches[0], False
                return None, len(matches) > 1
            if re.search(r"\b(?:добавил|создал|перенес|перекрасил|обновил)\b", content, re.IGNORECASE):
                break
        return None, False

    def _preparse_task_update(
        self,
        command: str,
        schedule: dict[str, Any],
        *,
        history: list[dict[str, Any]] | None = None,
        memory_context: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        text = normalise_text(command)
        has_update_verb = bool(re.search(
            r"\b(?:передвин\w*|перенес\w*|перемест\w*|сдвин\w*|отодвин\w*|"
            r"измени\w*|переимен\w*|обнови\w*)\b",
            text,
        ))
        pronoun_reference = bool(re.search(
            r"\b(?:его|ее|её|этот дедлайн|эту задачу|последн\w*|только что добавлен\w*)\b",
            text,
        ))
        explicit_deadline_reference = bool(
            re.search(r"\b(?:дедлайн\w*|задач\w*)\b", text)
            and re.search(r"\b(?:время|срок|назван\w*|переимен\w*|до\s+\d{1,2}|на\s+\d{1,2}|в\s+\d{1,2})\b", text)
        )
        uses_reference = pronoun_reference or explicit_deadline_reference
        if not explicit_deadline_reference and re.search(r"\b(?:событи\w*|мероприяти\w*)\b",text):
            # A request explicitly naming an event must not reuse a prior task.
            return None
        if not has_update_verb or not uses_reference:
            return None

        task, ambiguous = self._resolve_recent_task_reference(
            history or [], memory_context or {}, schedule
        )
        if ambiguous:
            return {"clarification": "Нашёл несколько подходящих дедлайнов или не смог подтвердить последний. Уточните название задачи."}
        if task is None:
            return None

        changes: dict[str, Any] = {}
        wants_rename = bool(re.search(r"\b(?:назван\w*|назови\w*|переимен\w*|имя)\b", text))
        if wants_rename:
            new_title = extract_quoted_title(command)
            if not new_title:
                title_match = re.search(
                    r"(?:название|назови|переименуй)\s+(?:на|в)\s+(.+)$",
                    command,
                    flags=re.IGNORECASE,
                )
                if title_match:
                    new_title = title_match.group(1).strip(" \t\n\r,.;:—-«»\"'")
            if new_title:
                changes["title"] = new_title

        # Accept the common command form "перенеси его на 17 00".
        time_command = re.sub(r"\bна(?=\s*\d)", "в", command, count=1, flags=re.IGNORECASE)
        time_minute = parse_single_time(time_command)
        explicit_date = extract_deadline_date(command, self._local_now())
        period = schedule.get("period", "Week") if isinstance(schedule, dict) else "Week"

        day_index = task.get("day_index")
        if explicit_date is not None:
            if period == "Day":
                day_index = 0
            elif period == "Month":
                day_index = min(explicit_date.day - 1, 27)
            else:
                day_index = explicit_date.weekday()
            changes["deadline"] = explicit_date.isoformat()
            changes["day_index"] = day_index
            old_start = task.get("start_time_in_minutes")
            if time_minute is None and old_start is not None:
                time_minute = int(old_start) % 1440

        if time_minute is not None:
            if day_index is None:
                deadline = task.get("deadline")
                if deadline:
                    try:
                        due = datetime.fromisoformat(str(deadline)).date()
                        day_index = due.weekday() if period == "Week" else max(0, due.day - 1)
                    except ValueError:
                        day_index = None
            if day_index is None:
                return {"clarification": "У дедлайна не указан день. Сначала уточните дату, затем можно назначить время."}
            changes["day_index"] = int(day_index)
            changes["start_time_in_minutes"] = int(day_index) * 1440 + int(time_minute)

        if not changes:
            return {"clarification": "Уточните, что изменить у этого дедлайна: название, дату или время."}

        return {
            "task_id": int(task["id"]),
            "old_title": str(task.get("title", "Задача")),
            "changes": changes,
        }

    def _execute_task_update(
        self,
        *,
        schedule_id: int | None,
        command: str,
        request: dict[str, Any],
    ) -> dict[str, Any]:
        if schedule_id is None:
            return self._result("clarification_required", "Сначала выберите расписание с нужным дедлайном.")
        payload = {
            "action": "update",
            "schedule_id": schedule_id,
            "task_id": int(request["task_id"]),
            **request["changes"],
        }
        trace_event("agent.dispatch", agent="TaskAgent", action="update_task", arguments=payload)
        result = self.task_agent.run_with_llm(payload, command=command)
        trace_event(
            "agent.result", agent="TaskAgent", action="update_task",
            success=bool(result.get("success")), task=result.get("task"),
            error=result.get("message") if not result.get("success") else None,
        )
        if not result.get("success"):
            return {
                **self._result("error", result.get("message", "Не удалось обновить дедлайн.")),
                "intent": {"intent": "update_task", "task_id": payload["task_id"]},
                "task_result": result,
                "agents_called": ["TaskAgent"],
                "agent_results": [{"agent": "TaskAgent", "action": "update_task", "status": "error"}],
            }
        task = result.get("task", {})
        title = str(task.get("title") or request.get("old_title") or "Задача")
        pieces = [f"Обновил дедлайн «{title}»."]
        if "start_time_in_minutes" in request["changes"]:
            minute = int(task["start_time_in_minutes"]) % 1440
            pieces.append(f"Время — {minute // 60:02d}:{minute % 60:02d}.")
        if "deadline" in request["changes"] and task.get("deadline"):
            pieces.append(f"Срок — {task['deadline']}.")
        intent = {
            "intent": "update_task",
            "task_id": int(task.get("id", request["task_id"])),
            "title": title,
        }
        if "start_time_in_minutes" in request["changes"]:
            intent["start_time_in_minutes"] = int(task["start_time_in_minutes"])
        return {
            "status": "ok",
            "success": True,
            "message": " ".join(pieces),
            "intent": intent,
            "task_result": result,
            "agents_called": ["TaskAgent"],
            "agent_results": [{
                "agent": "TaskAgent", "action": "update_task", "status": "ok",
                "llm_used": result.get("llm_used", False),
            }],
        }

    def _apply_explicit_user_constraints(
        self, intent: CommandIntent, command: str, schedule_period: str = "Week"
    ) -> CommandIntent:
        """Explicit date/time/day/title data from the user outranks any model guess."""
        updates: dict[str, Any] = {}
        text = normalise_text(command)

        explicit_color = extract_color(text)
        updates["color"] = explicit_color

        if intent.intent == "create_event":
            explicit_days = extract_weekday_indices(text)
            if explicit_days:
                updates["days_of_week"] = explicit_days
                grouped = bool(re.search(
                    r"\b(?:каждый день|ежедневно|во все дни|все дни недели|без выходных|во все будние дни|все будние дни|по будням|в будни|каждый будний день|каждые будни|в будние дни|в рабочие дни|по рабочим дням|по выходным|каждые выходные|в выходные дни|на выходных|в выходные)\b",
                    text,
                ))
                has_explicit_frequency = bool(re.search(
                    r"\b(?:\d+|один|одна|одно|два|две|пару|три|четыре|пять|шесть|семь)\s*(?:раз(?:а|ов)?\s*)?(?:в|за)\s+недел",
                    text,
                ))
                if grouped or not has_explicit_frequency:
                    updates["sessions_per_week"] = len(explicit_days)
            time_range = parse_time_range(command)
            if time_range:
                start, end = time_range
                updates["event_start_time"] = f"{start // 60:02d}:{start % 60:02d}"
                updates["event_end_time"] = f"{end // 60:02d}:{end % 60:02d}"
                updates["estimated_duration_minutes"] = end - start
            else:
                single_time = parse_single_time(command)
                if single_time is not None:
                    updates["event_start_time"] = f"{single_time // 60:02d}:{single_time % 60:02d}"
                if self._has_explicit_duration(command):
                    updates["estimated_duration_minutes"] = parse_duration_minutes(command)
            explicit_title = extract_event_title(command)
            if explicit_title:
                updates["title"] = explicit_title
            elif any(token in text for token in ("трениров", "спорт", "йог", "учеб", "работ", "пробеж")):
                updates["title"] = self._event_title_from_command(command)

        elif intent.intent == "create_task":
            explicit_date = extract_deadline_date(command, self._local_now())
            if explicit_date is not None:
                updates["deadline"] = explicit_date.isoformat()
                if schedule_period == "Day":
                    updates["day_index"] = 0
                elif schedule_period == "Month":
                    updates["day_index"] = min(explicit_date.day - 1, 27)
                else:
                    updates["day_index"] = explicit_date.weekday()
            explicit_title = extract_task_title(command)
            if explicit_title:
                updates["title"] = explicit_title
            time_minute = parse_single_time(command)
            if time_minute is not None and updates.get("day_index", intent.day_index) is not None:
                day_index = updates.get("day_index", intent.day_index)
                updates["start_time_in_minutes"] = int(day_index) * 1440 + time_minute

        return intent.model_copy(update=updates)

    def _get_intent_parser(self):
        if self._intent_parser is None:
            try:
                from .llm_config import create_chat_model
            except ImportError as exc:
                raise RuntimeError(
                    "Не установлены зависимости LLM. Выполните: python -m pip install -r requirements.txt"
                ) from exc

            llm = create_chat_model("orchestrator")
            mode = os.getenv("CLOUD_INTENT_MODE", "function_calling").strip().lower()
            if mode not in {"function_calling", "json_mode"}:
                raise RuntimeError("CLOUD_INTENT_MODE должен быть function_calling или json_mode.")
            self._intent_parser = llm.with_structured_output(CommandIntent, method=mode, include_raw=True)
        return self._intent_parser

    @staticmethod
    def _serialize_context_json(value: Any, limit: int) -> str:
        """Serializes structured context for the LLM prompt without losing Unicode."""
        return json.dumps(value, ensure_ascii=False, default=str)[:limit]

    def _get_graph(self):
        if self._graph is not None:
            return self._graph

        try:
            from langchain_core.messages import HumanMessage, SystemMessage
            from langgraph.graph import END, START, StateGraph
        except ImportError as exc:
            raise RuntimeError(
                "Не установлены LangGraph/LangChain. Выполните: python -m pip install -r requirements.txt"
            ) from exc

        def recognize(state: OrchestratorState) -> dict[str, Any]:
            history = self._normalise_chat_history(state.get("chat_history"))
            recurring, event_context = self._prepare_recurring_intent(state["command"], [])
            if recurring.intent == "create_event":
                trace_event(
                    "orchestrator.intent_recognized", source="deterministic_recurring_parser",
                    intent=recurring.model_dump(exclude_none=True),
                )
                return {
                    "intent": recurring,
                    "event_context": event_context,
                    "agent_results": [{"step": "intent_recognition", "intent": recurring.intent}],
                }

            now = self._local_now()
            schedule_meta = state.get("schedule_meta", {})
            context = (
                f"Текущая дата и время: {now.isoformat()}\n"
                f"Часовой пояс: {now.tzinfo}\n"
                f"Выбранное расписание: {schedule_meta or 'не передано'}\n"
                f"ID выбранного расписания (может отсутствовать): {state.get('schedule_id')}\n"
                f"Текущий снимок расписания (только чтение): {json.dumps(state.get('schedule_snapshot') or {}, ensure_ascii=False, default=str)[:9000]}\n"
                f"Контекст сохранённых версий расписания: {state.get('schedule_version_context') or 'возвратов к версиям не было'}\n"
                "Используй снимок только для понимания запроса. Перед изменением обязательно получи актуальные записи через TaskAgent. "
                "Если расписание было восстановлено, не возвращай отменённые изменения."
            )
            history_text = "\n".join(
                f"{item.get('role', 'unknown')}: {item.get('content', '')}"
                for item in history[-24:]
            ) or "История диалога отсутствует."
            memory_text = self._serialize_context_json(state.get("memory_context") or {}, 7000)
            parser = self._get_intent_parser()
            trace_event(
                "orchestrator.intent_parser.started",
                history_count=len(history),
                schedule_meta=schedule_meta,
                working_state_present=bool((state.get("memory_context") or {}).get("working_state")),
            )
            parser_started = time.perf_counter()
            from Application.Agents.common.runtime import invoke_with_transport_retry
            parsed = invoke_with_transport_retry(parser, [
                SystemMessage(content=SYSTEM_PROMPT + ("\nВерни только JSON-объект по схеме: " + json.dumps(CommandIntent.model_json_schema(), ensure_ascii=False) if os.getenv("CLOUD_INTENT_MODE", "function_calling").strip().lower() == "json_mode" else "")),
                HumanMessage(content=(
                    f"Контекст:\n{context}\n\n"
                    f"Постоянная память (предпочтения, эпизоды, текущая незавершённая операция):\n"
                    f"{memory_text}\n\n"
                    f"Предыдущие сообщения (только контекст, не выполняй их повторно):\n"
                    f"{history_text}\n\n"
                    f"Новая команда пользователя:\n{state['command']}"
                )),
            ], "orchestrator")
            if isinstance(parsed, dict) and "raw" in parsed and "parsed" in parsed:
                raw = parsed.get("raw")
                metadata = getattr(raw, "response_metadata", None) or {}
                usage = getattr(raw, "usage_metadata", None) or {}
                if not usage:
                    usage = metadata.get("token_usage") or metadata.get("usage") or {}
                error = parsed.get("parsing_error")
                input_count = usage.get("input_tokens", usage.get("prompt_tokens"))
                output_count = usage.get("output_tokens", usage.get("completion_tokens"))
                total_count = usage.get("total_tokens")
                trace_event("orchestrator.model_response", agent="orchestrator",
                            finish_reason=metadata.get("finish_reason"),
                            valid_call_count=len(getattr(raw, "tool_calls", None) or []),
                            invalid_call_count=len(getattr(raw, "invalid_tool_calls", None) or []),
                            input_count=input_count, output_count=output_count, total_count=total_count,
                            usage_available=input_count is not None or output_count is not None,
                            model=os.getenv("SECRETARY_EVAL_MODEL"),
                            duration_ms=round((time.perf_counter() - parser_started) * 1000, 2),
                            parsing_error_type=type(error).__name__ if error else None)
                if error or parsed["parsed"] is None:
                    trace_event("orchestrator.intent_parser.rejected", reason="invalid_structured_output")
                    # No operation was approved. Ask for clarification instead of executing a guess.
                    return {"intent": CommandIntent(intent="clarify", clarification_question="Не удалось однозначно распознать команду. Уточните действие, название и необходимые параметры."),
                            "agent_results": [{"step": "intent_recognition", "intent": "clarify", "source": "invalid_structured_output"}]}
                parsed = parsed["parsed"]
            if not isinstance(parsed, CommandIntent):
                parsed = CommandIntent.model_validate(parsed)
            if self._is_read_query(state["command"]) and parsed.intent in {"create_task", "create_event", "update_task", "delete_task", "rebalance_schedule", "recolor_events"}:
                parsed = CommandIntent(intent="clarify", clarification_question="Вы хотите только получить сведения или изменить расписание? Уточните действие.")
            parsed = self._normalise_recurring_event_intent(parsed, state["command"])
            schedule_period = schedule_meta.get("period", "Week") if isinstance(schedule_meta, dict) else "Week"
            parsed = self._apply_explicit_user_constraints(parsed, state["command"], schedule_period)
            parsed = parsed.model_copy(update={
                "color": extract_color(state["command"]),
                "report_event_count": self._requests_event_count(state["command"]),
            })
            trace_event(
                "orchestrator.intent_recognized", source="llm_structured_output",
                intent=parsed.model_dump(exclude_none=True),
            )
            return {
                "intent": parsed,
                "agent_results": [{"step": "intent_recognition", "intent": parsed.intent}],
            }

        def route_after_recognition(state: OrchestratorState) -> str:
            intent = state["intent"].intent
            if intent in self.TASK_INTENTS:
                route = "task_operation"
            elif intent in self.PLANNING_INTENTS:
                route = "get_schedule_items"
            elif intent in self.SCHEDULE_OPTIMIZATION_INTENTS:
                route = "planner_rebalance"
            else:
                route = "finish_without_agent"
            trace_event("orchestrator.graph_route", intent=intent, destination=route)
            return route

        def route_after_get(state: OrchestratorState) -> str:
            result = state.get("task_result", {})
            return "planner" if result.get("success") else "finish_without_agent"

        builder = StateGraph(OrchestratorState)
        builder.add_node("recognize", recognize)
        builder.add_node("task_operation", self._run_task_operation)
        builder.add_node("planner_rebalance", self._run_planner_rebalance)
        builder.add_node("get_schedule_items", self._get_schedule_items)
        builder.add_node("planner", self._run_planner)
        builder.add_node("conflict", self._run_conflict)
        builder.add_node("explanation", self._run_explanation)
        builder.add_node("finish_without_agent", self._finish_without_agent)
        builder.add_node("finish_planning", self._finish_planning)

        builder.add_edge(START, "recognize")
        builder.add_conditional_edges(
            "recognize",
            route_after_recognition,
            {
                "task_operation": "task_operation",
                "planner_rebalance": "planner_rebalance",
                "get_schedule_items": "get_schedule_items",
                "finish_without_agent": "finish_without_agent",
            },
        )
        builder.add_edge("task_operation", END)
        builder.add_edge("planner_rebalance", END)
        builder.add_conditional_edges(
            "get_schedule_items",
            route_after_get,
            {"planner": "planner", "finish_without_agent": "finish_without_agent"},
        )
        builder.add_edge("planner", "conflict")
        builder.add_edge("conflict", "explanation")
        builder.add_edge("explanation", "finish_planning")
        builder.add_edge("finish_without_agent", END)
        builder.add_edge("finish_planning", END)

        self._graph = builder.compile()
        return self._graph

    def _run_planner_rebalance(self, state: OrchestratorState) -> dict[str, Any]:
        schedule_id = state.get("schedule_id")
        command = str(state.get("command", ""))
        result = self.planner_agent.run_rebalance_with_llm(
            self._schedule_optimization_parameters(schedule_id, command),
            command=command,
            version_context=state.get("schedule_version_context") or {},
        )
        return {
            "task_result": result,
            "status": "ok" if result.get("success") else "error",
            "message": result.get("message", "Не удалось перераспределить расписание."),
            "agent_results": [{
                "agent": "PlannerAgent",
                "action": "rebalance",
                "status": "ok" if result.get("success") else "error",
                "llm_used": result.get("llm_used", False),
                "fallback": result.get("fallback"),
            }],
        }

    def _run_task_operation(self, state: OrchestratorState) -> dict[str, Any]:
        intent = state["intent"]
        schedule_id = state.get("schedule_id")

        if intent.intent == "recolor_events":
            parsed_scope = self._parse_recolor_command(str(state.get("command", ""))) or {}
            recolor = self._execute_recolor_events(
                schedule_id=schedule_id,
                command=str(state.get("command", "")),
                scope=intent.event_scope or parsed_scope.get("scope"),
                color=intent.color or parsed_scope.get("color") or extract_color(str(state.get("command", ""))),
            )
            return {
                "status": recolor.get("status", "error"),
                "message": recolor.get("message", "Не удалось изменить цвет событий."),
                "task_result": recolor.get("task_result"),
                "explanation_result": recolor.get("explanation_result"),
                "agent_results": recolor.get("agent_results", []),
            }

        action_by_intent = {
            "create_task": "create",
            "create_event": (
                "replace_recurring_events" if intent.sessions_per_week is not None else "create_events"
            ),
            "list_tasks": "get",
            "list_schedule": "get",
            "get_task": "get",
            "update_task": "update",
            "delete_task": "delete",
        }
        action = action_by_intent[intent.intent]
        payload: dict[str, Any] = {"action": action}
        if schedule_id is not None:
            payload["schedule_id"] = schedule_id

        if intent.intent == "create_task":
            if not intent.title or not intent.title.strip():
                return {
                    "status": "clarification_required",
                    "message": "Как назвать задачу?",
                    "missing_fields": ["title"],
                }
            for field in (
                "title", "description", "deadline", "priority", "status",
                "day_index", "start_time_in_minutes", "end_time_in_minutes",
                "estimated_duration_minutes", "color",
            ):
                value = getattr(intent, field)
                if value is not None:
                    payload[field] = value

        elif intent.intent == "create_event":
            try:
                event_command = state.get("event_context") or state["command"]
                payload["events"] = self._build_event_records(
                    intent, event_command, state.get("schedule_meta", {})
                )
                if action == "replace_recurring_events":
                    payload["replace_title"] = intent.title or "Событие"
                    if payload["replace_title"].casefold() == "тренировка":
                        payload["replace_titles"] = ["Событие"]
            except ValueError as exc:
                return {"status": "clarification_required", "message": str(exc)}

        elif intent.intent in {"list_tasks", "list_schedule"}:
            payload["item_type"] = "task" if intent.intent == "list_tasks" else "all"
            if intent.intent == "list_tasks":
                for field in ("priority", "status"):
                    value = getattr(intent, field)
                    if value is not None:
                        payload[field] = value

        elif intent.intent in {"get_task", "update_task", "delete_task"}:
            if intent.task_id is None:
                return {
                    "status": "clarification_required",
                    "message": "Уточните название и срок задачи (для события — название, день и время). Не буду менять запись, пока цель не определена.",
                }
            payload["task_id"] = intent.task_id
            if intent.intent == "update_task":
                for field in (
                    "title", "description", "deadline", "priority", "status",
                    "day_index", "start_time_in_minutes", "end_time_in_minutes",
                    "estimated_duration_minutes", "color",
                ):
                    value = getattr(intent, field)
                    if value is not None:
                        payload[field] = value
            if intent.intent == "delete_task" and not state.get("confirmed", False):
                return {
                    "status": "confirmation_required",
                    "message": (
                        f"Подтвердите удаление задачи с ID {intent.task_id}. "
                        "До отдельного подтверждения задача не удалена."
                    ),
                }

        if intent.intent == "create_event":
            replacement_title = payload.get("replace_title")
            batch_result = self._execute_event_batch(
                events=payload["events"],
                command=state["command"],
                schedule_id=schedule_id,
                schedule_meta=state.get("schedule_meta", {}),
                intent=intent.model_dump(exclude_none=True),
                replace_title=replacement_title,
                replace_titles=payload.get("replace_titles"),
                report_event_count=bool(intent.report_event_count),
            )
            # Keep LangGraph's typed CommandIntent in state; _execute_event_batch
            # returns a user-facing intent payload for direct routes.
            return {
                key: value for key, value in batch_result.items()
                if key not in {"intent", "agents_called", "success"}
            }

        version_context = state.get("schedule_version_context") or {}
        agent_command = state["command"]
        if version_context.get("note"):
            agent_command += f"\nКонтекст версии расписания: {version_context['note']}"
        result = self.task_agent.run_with_llm(payload, command=agent_command)
        trace = {
            "agent": "TaskAgent",
            "action": action,
            "status": "ok" if result.get("success") else "error",
        }
        if not result.get("success"):
            return {
                "task_result": result,
                "agent_results": [trace],
                "status": "error",
                "message": result.get("message", "TaskAgent не смог выполнить запрос."),
            }

        if intent.intent == "create_event":
            created = result.get("events", [])
            message = self._format_created_events(created, state.get("schedule_meta", {}))
        elif intent.intent == "create_task":
            task = result.get("task", {})
            title = task.get("title") or intent.title or "Задачу"
            deadline = task.get("deadline")
            message = f"Добавил задачу «{title}»."
            if deadline:
                message += f" Срок — {deadline}."
                if task.get("start_time_in_minutes") is not None and task.get("end_time_in_minutes") is None:
                    minute = int(task["start_time_in_minutes"]) % 1440
                    message += f" Время — {minute // 60:02d}:{minute % 60:02d}."
            else:
                message += " Срок не указан, поэтому задача сохранена без даты."
        elif intent.intent == "list_tasks":
            tasks = result.get("tasks", [])
            count = len(tasks)
            message = f"В расписании {count} {self._plural_ru(count, ('дедлайн', 'дедлайна', 'дедлайнов'))}."
            if tasks:
                message += " " + "; ".join(
                    f"«{item.get('title', 'Без названия')}»" + (f" — до {item['deadline']}" if item.get("deadline") else " — без даты")
                    for item in tasks[:5]
                ) + "."
                if count > 5:
                    message += f" Ещё {count - 5}."
        elif intent.intent == "list_schedule":
            events = result.get("events", [])
            tasks = result.get("tasks", [])
            message = (
                f"В расписании {len(events)} {self._plural_ru(len(events), ('событие', 'события', 'событий'))} "
                f"и {len(tasks)} {self._plural_ru(len(tasks), ('дедлайн', 'дедлайна', 'дедлайнов'))}."
            )
            names = [item.get("title", "Без названия") for item in [*events[:3], *tasks[:2]]]
            if names:
                message += " Сейчас в нём: " + ", ".join(f"«{name}»" for name in names) + "."
        elif intent.intent == "delete_task":
            message = f"Удалил задачу с ID {intent.task_id}."
        elif intent.intent == "update_task":
            updated = result.get("task", {})
            message = f"Обновил задачу «{updated.get('title') or intent.title or intent.task_id}»."
        elif intent.intent == "get_task":
            item = result.get("item") or result.get("task") or {}
            message = f"Задача «{item.get('title', 'Без названия')}»."
            if item.get("deadline"):
                message += f" Срок — {item['deadline']}."
            else:
                message += " Дата не указана."
        else:
            message = result.get("message", "Готово.")

        return {
            "task_result": result,
            "agent_results": [trace],
            "status": "ok",
            "message": message,
        }

    @classmethod
    def _prepare_recurring_intent(
        cls,
        command: str,
        history: list[dict[str, str]],
    ) -> tuple[CommandIntent, str]:
        # Follow-up context is now supplied by persistent working memory.
        # Do not infer pending operations from the wording of an old assistant message.
        recurring = cls._preparse_explicit_recurring_activity(command)
        if recurring.intent == "create_event":
            recurring = recurring.model_copy(update={
                "report_event_count": cls._requests_event_count(command),
                "color": extract_color(command),
            })
            sessions = recurring.sessions_per_week or 1
            explicit_days = cls._extract_weekday_indices(command)
            ordinal_days = cls._ordinal_weekday_selection(command, sessions)
            selected_days = explicit_days or ordinal_days
            if selected_days:
                recurring = recurring.model_copy(update={"days_of_week": selected_days})
        return recurring, command

    @staticmethod
    def _is_week_boundary_spacing_feedback(command: str) -> bool:
        text = normalise_text(command)
        mentions_monday = bool(re.search(r"\b(?:понедельник\w*|пн)\b", text))
        mentions_sunday = bool(re.search(r"\b(?:воскресен\w*|вскр?|вс)\b", text))
        mentions_cycle_problem = bool(re.search(
            r"зациклив\w*|циклич\w*|подряд|рядом|сосед\w*|стык\w* недели|границ\w* недели",
            text,
        ))
        return mentions_monday and mentions_sunday and mentions_cycle_problem

    @staticmethod
    def _is_confirmation(command: str) -> bool:
        return bool(re.fullmatch(
            r"\s*(?:да|давай|согласен|согласна|подтверждаю|переноси|перенеси|ок|хорошо|ага)[.! ]*\s*",
            normalise_text(command),
        ))

    @staticmethod
    def _is_decline(command: str) -> bool:
        return bool(re.fullmatch(
            r"\s*(?:нет|не надо|отмена|оставь как есть|не меняй)[.! ]*\s*",
            normalise_text(command),
        ))

    @staticmethod
    def _has_pending_week_boundary_proposal(history: list[dict[str, str]]) -> bool:
        last_assistant = next(
            (item.get("content", "") for item in reversed(history) if item.get("role") == "assistant"),
            "",
        )
        text = normalise_text(last_assistant)
        return "подтверди перенос" in text and "воскресенья на субботу" in text

    def _propose_week_boundary_shift(self, schedule_id: int | None) -> dict[str, Any]:
        if schedule_id is None:
            return self._result("clarification_required", "Сначала выберите расписание.")
        suggestion = self.planner_agent.suggest_week_boundary_shift(schedule_id)
        if suggestion is None:
            return self._result(
                "clarification_required",
                "Да, воскресенье и понедельник соседствуют в повторяющейся неделе. "
                "Но я не нашёл безопасный перенос воскресной или понедельничной тренировки: "
                "возможный день может быть занят. Уточните, какой день можно освободить.",
            )
        schedule = self._schedule_snapshot(schedule_id)
        title = suggestion["title"]
        changed_ids = set(suggestion["day_changes"])
        resulting_days = sorted({
            (int(item.get("day_index", 0)) + suggestion["target_offset"] if int(item.get("id", -1)) in changed_ids else int(item.get("day_index", 0))) % 7
            for item in schedule.get("events", [])
            if item.get("type", "event") == "event"
            and str(item.get("title", "")).casefold() == title.casefold()
            and "повторяется каждую неделю" in str(item.get("description", "")).casefold()
        })
        day_names = ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье")
        days_label = ", ".join(day_names[day] for day in resulting_days)
        message = (
            "Да, верно: воскресенье и следующий понедельник идут подряд, если неделя повторяется. "
            f"Предлагаю перенести воскресную часть серии «{title}» на субботу. "
            f"Тогда тренировки будут: {days_label}. Время, длительность и цвет сохранятся. "
            "Подтверди перенос: напиши «да»; для отказа — «нет»."
        )
        return {
            "status": "clarification_required",
            "success": False,
            "message": message,
            "intent": {"intent": "clarify", "title": title},
            "agents_called": ["PlannerAgent"],
            "optimization_suggestion": {
                "agent": "PlannerAgent",
                "action": "move_week_boundary_session",
                "day_changes": suggestion["day_changes"],
            },
        }

    @staticmethod
    def _schedule_snapshot(schedule_id: int) -> dict[str, Any]:
        from Application.Database import database
        return database.get_schedule(schedule_id)

    def _confirm_week_boundary_shift(self, schedule_id: int | None) -> dict[str, Any]:
        if schedule_id is None:
            return self._result("clarification_required", "Сначала выберите расписание.")
        result = self.planner_agent.move_week_boundary_series(schedule_id)
        return {
            "status": "ok" if result.get("success") else "error",
            "success": bool(result.get("success")),
            "message": result.get("message", "Не удалось перенести тренировку."),
            "intent": {"intent": "rebalance_schedule", "strategy": "weekly_boundary_spacing"},
            "agents_called": ["PlannerAgent"],
            "optimization_result": result,
        }

    @staticmethod
    def _is_provider_permission_error(exc: Exception) -> bool:
        status = getattr(exc, "status_code", None)
        response = getattr(exc, "response", None)
        if status is None and response is not None:
            status = getattr(response, "status_code", None)
        name = type(exc).__name__.casefold()
        text = str(exc).casefold()
        return status == 403 or "permissiondenied" in name or "error code: 403" in text

    @staticmethod
    def _selected_model_id() -> str:
        try:
            from Application.Database.model_settings import DEFAULT_MODEL_ID, get_selected_model
            return get_selected_model() or DEFAULT_MODEL_ID
        except Exception:
            return os.getenv("CLOUD_MODEL", "неизвестная модель")

    @staticmethod
    def _is_rebalance_schedule_command(command: str) -> bool:
        text = normalise_text(command)
        has_distribution_verb = bool(re.search(
            r"\b(?:разбей|распредели|перераспредели|перегруппируй|перегруппировать|разнеси|перемести|оптимизируй|сбалансируй)\w*\b", text
        ))
        has_single_event_constraint = bool(re.search(
            r"(?:не\s+более|не\s+больше|максимум)\s+(?:одного|одна|1)\s+"
            r"(?:событи\w*|заняти\w*)\s+(?:в|на)\s+день|"
            r"в\s+каждый\s+(?:день|из\s+дней).{0,80}(?:одн\w*\s+событи\w*|не\s+более)",
            text,
        ))
        has_balance_objective = bool(re.search(
            r"(?:по\s+минимуму|миним\w*.{0,35}(?:загруженн\w*|нагрузк\w*|занятост\w*)|"
            r"(?:равномерн\w*|сбалансированн\w*).{0,45}(?:распредел\w*|загруженн\w*|нагрузк\w*)|"
            r"(?:меньше|минимальн\w*)\s+загруженн\w*|разгруз\w*.{0,35}дни)",
            text,
        ))
        has_week_scope = bool(re.search(
            r"(?:по\s+недел\w*|на\s+недел\w*|в\s+течение\s+недел\w*|кажд\w*\s+день|дни\s+недел\w*)",
            text,
        ))
        mentions_schedule_items = bool(re.search(
            r"\b(?:событи\w*|заняти\w*|расписани\w*|встреч\w*|дел\w*)\b",
            text,
        ))
        has_color_scope = bool(extract_color(text)) and bool(re.search(r"\bтолько\b", text))
        has_farthest_apart_request = bool(re.search(
            r"(?:как\s+можно\s+дальше|дальше\s+друг\s+от\s+друга|максимально\s+далеко|на\s+максимальном\s+расстоянии)",
            text,
        ))
        color_spread_request = has_color_scope and has_farthest_apart_request and has_distribution_verb
        has_actionable_rebalance_phrase = bool(re.search(r"\bсделай\s+так\b", text))
        explicit_constraint = has_single_event_constraint and (
            has_distribution_verb or has_actionable_rebalance_phrase
        )
        general_rebalance = (
            has_distribution_verb
            and mentions_schedule_items
            and (has_week_scope or has_balance_objective)
        )
        return color_spread_request or explicit_constraint or general_rebalance

    @staticmethod
    def _schedule_optimization_parameters(schedule_id: int | None, command: str) -> dict[str, Any]:
        text = normalise_text(command)
        has_color_scope = bool(extract_color(text)) and bool(re.search(r"\bтолько\b", text))
        color = extract_color(text) if has_color_scope else None
        spread_apart = bool(re.search(
            r"(?:как\s+можно\s+дальше|дальше\s+друг\s+от\s+друга|максимально\s+далеко|на\s+максимальном\s+расстоянии)",
            text,
        ))
        adjust_time = bool(re.search(r"время.{0,30}(?:выбери|выбрать|произвольно|на свое усмотрение)", text))
        has_explicit_daily_cap = bool(re.search(
            r"(?:не\s+более|не\s+больше|максимум)\s+(?:одного|одна|1)\s+"
            r"(?:событи\w*|заняти\w*)\s+(?:в|на)\s+день|"
            r"в\s+каждый\s+(?:день|из\s+дней).{0,80}(?:одн\w*\s+событи\w*|не\s+более)",
            text,
        ))
        strategy = (
            "spread_apart" if color and spread_apart
            else "balanced" if has_explicit_daily_cap
            else "balanced_load"
        )
        return {
            "schedule_id": schedule_id,
            "max_events_per_day": 1 if has_explicit_daily_cap else 7,
            "strategy": strategy,
            "scope_color": color,
            "adjust_time": adjust_time,
        }

    def _execute_schedule_rebalance(
        self,
        *,
        schedule_id: int | None,
        command: str,
        version_context: dict[str, Any] | None,
        schedule_meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if schedule_id is None:
            return {
                "status": "clarification_required",
                "success": False,
                "message": "Сначала выберите расписание, которое нужно перераспределить.",
                "intent": {"intent": "rebalance_schedule", "max_events_per_day": 1},
                "agents_called": [],
            }

        parameters = self._schedule_optimization_parameters(schedule_id, command)
        if parameters.get("strategy") == "balanced_load":
            return self._execute_balanced_load_rebalance(
                schedule_id=schedule_id,
                command=command,
                schedule_meta=schedule_meta or {},
                version_context=version_context or {},
            )
        result = self.planner_agent.run_rebalance_with_llm(
            parameters,
            command=command,
            version_context=version_context or {},
        )
        success = bool(result.get("success"))
        return {
            "status": "ok" if success else "error",
            "success": success,
            "message": result.get("message", "Не удалось перераспределить расписание."),
            "intent": {
                "intent": "rebalance_schedule",
                "max_events_per_day": 1,
                "scope_color": parameters.get("scope_color"),
                "strategy": parameters.get("strategy"),
            },
            "agents_called": ["PlannerAgent"],
            "agent_results": [{
                "agent": "PlannerAgent",
                "action": "rebalance",
                "status": "ok" if success else "error",
                "llm_used": result.get("llm_used", False),
                "fallback": result.get("fallback"),
            }],
            "optimization_result": result,
        }

    def _execute_balanced_load_rebalance(
        self,
        *,
        schedule_id: int,
        command: str,
        schedule_meta: dict[str, Any],
        version_context: dict[str, Any],
    ) -> dict[str, Any]:
        """TaskAgent read -> Planner proposal -> Conflict audit -> TaskAgent commit -> explanation."""
        traces: list[dict[str, Any]] = []
        period = str(schedule_meta.get("period", "Week"))
        read_result = self.task_agent.run_with_llm({
            "action": "get", "schedule_id": schedule_id, "item_type": "all",
        }, command=command)
        traces.append({"agent": "TaskAgent", "action": "read_before_rebalance",
                       "status": "ok" if read_result.get("success") else "error"})
        if not read_result.get("success"):
            return {
                "status": "error", "success": False,
                "message": read_result.get("message", "Не удалось прочитать расписание. Ничего не изменено."),
                "intent": {"intent": "rebalance_schedule", "strategy": "balanced_load"},
                "agents_called": [item["agent"] for item in traces], "agent_results": traces,
                "task_result": read_result,
            }

        plan = self.planner_agent.run_with_llm({
            "intent": "rebalance_schedule",
            "schedule": {"period": period},
            "events": read_result.get("events", []),
        }, command=command)
        traces.append({"agent": "PlannerAgent", "action": "plan_balanced_load",
                       "status": "ok" if plan.get("success") else "error",
                       "llm_used": plan.get("llm_used", False),
                       "fallback": plan.get("fallback")})
        intent = {"intent": "rebalance_schedule", "strategy": "balanced_load",
                  "objective": "minimize_daily_load"}
        if not plan.get("success"):
            message = str(plan.get("message", "Не удалось построить план."))
            clarification = any(word in message.casefold() for word in ("уточните", "укажите", "не указан", "неполный"))
            return {
                "status": "clarification_required" if clarification else "error",
                "success": False, "message": message, "intent": intent,
                "agents_called": [item["agent"] for item in traces], "agent_results": traces,
                "planner_result": plan,
            }

        conflict_result: dict[str, Any] = {"is_valid": True, "status": "ok", "conflicts": []}
        write_result: dict[str, Any] = {"success": True, "changed": False, "events": [], "moved_count": 0}
        if plan.get("moves"):
            moving_ids = {int(item["event_id"]) for item in plan["moves"]}
            proposals = [
                {
                    "title": move.get("title", "Событие"),
                    "day_index": int(move["to_day"]),
                    "start_time_in_minutes": move.get("start_time_in_minutes"),
                    "end_time_in_minutes": move.get("end_time_in_minutes"),
                }
                for move in plan["moves"]
                if move.get("start_time_in_minutes") is not None
                and move.get("end_time_in_minutes") is not None
            ]
            conflict_result = self.conflict_agent.run_with_llm({
                "schedule": {"period": period},
                "items": [item for item in read_result.get("items", [])
                          if int(item.get("id", -1)) not in moving_ids],
                "planner_result": {"event_creations": proposals},
                "schedule_version_context": version_context,
            }, command=command)
            traces.append({"agent": "ConflictAgent", "action": "audit_rebalance_plan",
                           "status": conflict_result.get("status", "error"),
                           "llm_used": conflict_result.get("llm_used", False)})
            if not conflict_result.get("is_valid"):
                explanation = self.explanation_agent.run_with_llm({
                    "intent": "rebalance_schedule",
                    "planner_result": plan,
                    "conflict_result": conflict_result,
                }, command=command)
                traces.append({"agent": "ExplanationAgent", "action": "explain_rejected_rebalance",
                               "status": explanation.get("status", "error"),
                               "llm_used": explanation.get("llm_used", False)})
                return {
                    "status": "error", "success": False,
                    "message": explanation.get("message", "Перераспределение отменено: найдены конфликты."),
                    "intent": intent, "agents_called": [item["agent"] for item in traces],
                    "agent_results": traces, "planner_result": plan,
                    "conflict_result": conflict_result, "explanation_result": explanation,
                }

            task_moves = [{
                "event_id": move["event_id"],
                "target_day_index": move["target_day_index"],
                "expected_day_index": move["expected_day_index"],
                "expected_start_time_in_minutes": move.get("expected_start_time_in_minutes"),
                "expected_end_time_in_minutes": move.get("expected_end_time_in_minutes"),
            } for move in plan["moves"]]
            write_result = self.task_agent.run_with_llm({
                "action": "move_events", "schedule_id": schedule_id, "moves": task_moves,
            }, command=command)
            traces.append({"agent": "TaskAgent", "action": "commit_rebalance",
                           "status": "ok" if write_result.get("success") else "error",
                           "llm_used": write_result.get("llm_used", False),
                           "fallback": write_result.get("fallback")})

        explanation = self.explanation_agent.run_with_llm({
            "intent": "rebalance_schedule",
            "schedule": {"period": period},
            "planner_result": plan,
            "operation_result": write_result,
            "conflict_result": conflict_result,
        }, command=command)
        traces.append({"agent": "ExplanationAgent", "action": "explain_rebalance",
                       "status": explanation.get("status", "error"),
                       "llm_used": explanation.get("llm_used", False)})
        success = bool(write_result.get("success"))
        return {
            "status": "ok" if success else "error",
            "success": success,
            "message": explanation.get("message", write_result.get("message", "Не удалось применить перераспределение.")),
            "intent": intent,
            "agents_called": [item["agent"] for item in traces],
            "agent_results": traces,
            "task_result": write_result,
            "planner_result": plan,
            "conflict_result": conflict_result,
            "explanation_result": explanation,
            "optimization_result": plan,
        }

    @staticmethod
    def _requests_event_count(command: str) -> bool:
        text = normalise_text(command)
        asks_count = bool(re.search(r"\b(?:сколько|количество|число)\b", text))
        mentions_events = bool(re.search(r"\b(?:событи\w*|заняти\w*|мероприяти\w*)\b", text))
        after_action = bool(re.search(r"\b(?:потом|после|в итоге|станет|будет)\b", text))
        return asks_count and mentions_events and after_action

    @staticmethod
    def _parse_distinct_color_command(command: str) -> dict[str, Any] | None:
        text = normalise_text(command)
        has_color_action = bool(re.search(
            r"\b(?:сделай|назначь|распредели|раскрась|перекрась|покрась|выбери)\b", text
        ))
        has_distinct_request = bool(re.search(
            r"(?:разн\w*\s+цвет\w*|разными\s+цветами|кажд\w*\s+событи\w*.{0,35}сво\w*\s+цвет\w*|"
            r"сво\w*\s+цвет\w*\s+кажд\w*\s+событи\w*)",
            text,
        ))
        number_words = {
            "один": 1, "одна": 1, "одно": 1, "два": 2, "две": 2,
            "три": 3, "четыре": 4, "пять": 5, "шесть": 6,
            "семь": 7, "восемь": 8,
        }
        count_match = re.search(r"\b(\d+|один|одна|одно|два|две|три|четыре|пять|шесть|семь|восемь)\s+цвет\w*", text)
        if not (has_color_action and (has_distinct_request or count_match)):
            return None
        requested_count = None
        if count_match:
            raw_count = count_match.group(1)
            requested_count = int(raw_count) if raw_count.isdigit() else number_words[raw_count]
        return {"scope_mode": "all", "requested_count": requested_count}

    def _execute_distinct_event_colors(
        self, *, schedule_id: int | None, command: str,
        requested_count: int | None = None,
    ) -> dict[str, Any]:
        if schedule_id is None:
            return self._result("clarification_required", "Сначала выберите расписание, события которого нужно раскрасить.")
        read = self.task_agent.run_with_llm(
            {"action": "get", "schedule_id": schedule_id, "item_type": "event"},
            command=command,
        )
        if not read.get("success"):
            return self._result("error", read.get("message", "Не удалось прочитать события расписания."))
        events = sorted(
            read.get("events", []),
            key=lambda item: (int(item.get("day_index", 0)), int(item.get("start_time_in_minutes", 0)), int(item.get("id", 0))),
        )
        event_count = len(events)
        if not event_count:
            return self._result("clarification_required", "В расписании пока нет событий для раскрашивания.")
        if requested_count is not None and requested_count != event_count:
            return self._result(
                "clarification_required",
                f"В расписании {event_count} событий, а вы указали {requested_count} цветов. Уточните, нужно ли назначить отдельный цвет каждому событию.",
            )
        palette = list(database.BASE_COLOR_PALETTE)
        if event_count > len(palette):
            return self._result(
                "clarification_required",
                f"В расписании {event_count} событий, но в палитре только {len(palette)} разных цветов. Разрешить повторение цветов? Ничего не менял.",
            )
        assignments = [
            {"event_id": int(item["id"]), "color": palette[index]["value"]}
            for index, item in enumerate(events)
        ]
        updated = self.task_agent.run_with_llm({
            "action": "update_events", "schedule_id": schedule_id,
            "color_assignments": assignments,
        }, command=command)
        if not updated.get("success"):
            return self._result("error", updated.get("message", "Не удалось назначить разные цвета."))
        distinct_count = len({str(item.get("color", "")).upper() for item in updated.get("events", [])})
        explanation = self.explanation_agent.run_with_llm({
            "intent": "assign_distinct_event_colors", "operation_result": updated,
            "event_count": event_count, "distinct_color_count": distinct_count,
        }, command=command)
        message = explanation.get("message") or f"Назначил {distinct_count} разных цветов {event_count} событиям."
        return {
            "status": "ok", "success": True, "message": message,
            "intent": {"intent": "assign_distinct_event_colors", "event_ids": [int(item["id"]) for item in events], "distinct_color_count": distinct_count},
            "agents_called": ["TaskAgent", "ExplanationAgent"],
            "agent_results": [
                {"agent": "TaskAgent", "action": "read_events_for_color_assignment", "status": "ok", "llm_used": read.get("llm_used", False)},
                {"agent": "TaskAgent", "action": "assign_distinct_event_colors", "status": "ok", "llm_used": updated.get("llm_used", False)},
                {"agent": "ExplanationAgent", "action": "explain_distinct_colors", "status": "ok", "llm_used": explanation.get("llm_used", False)},
            ],
            "task_result": updated, "explanation_result": explanation,
        }

    @staticmethod
    def _parse_recolor_command(command: str) -> dict[str, Any] | None:
        """Parse an event-color command without ever widening a failed scope to all events."""
        text = normalise_text(command)
        has_recolor_verb = bool(re.search(
            r"\b(?:перекрась|перекрасить|перекрашивай|покрась|покрасить|окрась|окрасить)\b|"
            r"\b(?:измени|изменить|поменяй|поменять|сделай)\b.{0,45}\bцвет\b",
            text,
        ))
        # Declarative repetition of a global color request is still a command.
        declarative_all = re.fullmatch(
            r"(?:повтори:\s*)?все\s+(?:(?:существующ\w*|текущ\w*)\s+)?события\s+должны\s+быть\s+[а-я]+[.!]?", text
        )
        if declarative_all and extract_color(text):
            return {"color": extract_color(text), "scope": None, "scope_mode": "all"}
        if not has_recolor_verb:
            return None

        color = extract_color(text)
        scope: str | None = None
        scope_mode = "all"

        # An explicitly named title is an exact match, not a fuzzy description match.
        quoted_title = extract_quoted_title(command)
        has_title_marker = bool(re.search(r"\b(?:с\s+)?названи\w*\b", text))
        if quoted_title and (has_title_marker or len(re.findall(r'[«“\"]', command)) >= 1):
            scope = quoted_title.strip()
            scope_mode = "title_exact"
        else:
            # Accept normal inflections and common typing slips such as "связнные".
            relation_patterns = (
                r"связ\w*\s+с\s+(.+?)",
                r"относящ\w*\s+к\s+(.+?)",
                r"касающ\w*\s+(.+?)",
                r"по\s+теме\s+(.+?)",
                r"с\s+названи\w*\s+(.+?)",
            )
            stop = r"(?=\s+в\s+(?:лаванд\w*|фиолет\w*|сирен\w*|голуб\w*|син\w*|бирюз\w*|тиффан\w*|мятн\w*|зелен\w*|зелён\w*|желт\w*|жёлт\w*|оранж\w*|красн\w*|ал\w*|коралл\w*|розов\w*|пинк\w*)\b|[,;.!?]|$)"
            for pattern in relation_patterns:
                match = re.search(pattern + stop, text)
                if match:
                    candidate = match.group(1).strip(" \t.,;:!?«»\"'")
                    if candidate:
                        scope = candidate
                        scope_mode = "related"
                        break

            if scope is None:
                has_scope_marker = bool(re.search(
                    r"\b(?:связ\w*|относящ\w*|касающ\w*|названи\w*|тем\w*)\b",
                    text,
                ))
                all_match = re.search(
                    r"\bвсе\s+(?:(?:обычн\w*|существующ\w*|текущ\w*|имеющ\w*|"
                    r"созданн\w*|добавленн\w*)\s+)*(?:событи\w*|заняти\w*)\b", text
                )
                explicitly_all = all_match is not None
                trailing_scope = ""
                if all_match:
                    trailing_scope = text[all_match.end():]
                    trailing_scope = re.sub(
                        r"^\s*(?:,?\s*)(?:которые|что)\s+были\s+(?:добавлен\w*|создан\w*)\s+(?:до\s+этого|ранее|раньше)\b",
                        "", trailing_scope,
                    )
                    trailing_scope = re.sub(r"^\s*(?:ранее|раньше|до\s+этого)\b", "", trailing_scope)
                    trailing_scope = re.split(
                        r"\bв\s+(?:лаванд\w*|фиолет\w*|сирен\w*|голуб\w*|син\w*|бирюз\w*|тиффан\w*|мятн\w*|зелен\w*|зелён\w*|желт\w*|жёлт\w*|оранж\w*|красн\w*|ал\w*|коралл\w*|розов\w*|пинк\w*)\b",
                        trailing_scope, maxsplit=1,
                    )[0]
                    trailing_scope = re.sub(r"\b(?:пожалуйста|прошу|мне)\b", "", trailing_scope).strip(" \t.,;:!?—-")
                if has_scope_marker or not explicitly_all or trailing_scope:
                    # If the user wrote a qualifier we do not understand, never
                    # interpret "all events" as permission to recolor everything.
                    scope = "__unresolved__"
                    scope_mode = "unresolved"
                else:
                    scope_mode = "all"

        return {"color": color, "scope": scope, "scope_mode": scope_mode}

    @staticmethod
    def _scope_tokens(scope: str | None) -> list[str]:
        if not scope:
            return []
        ignored = {
            "все", "всех", "события", "событий", "занятия", "занятий",
            "которые", "связаны", "связанные", "связанных", "только",
            "про", "для", "название", "названием", "теме", "тема",
        }
        tokens = []
        for token in re.findall(r"[а-яa-z0-9]+", normalise_text(scope)):
            if len(token) < 4 or token in ignored:
                continue
            # Russian case endings are handled by a conservative stem prefix.
            tokens.append(token[:4])
        return list(dict.fromkeys(tokens))

    def _execute_recolor_events(
        self, *, schedule_id: int | None, command: str, scope: str | None,
        scope_mode: str = "related", color: str | None,
    ) -> dict[str, Any]:
        if schedule_id is None:
            return self._result("clarification_required", "Сначала выберите расписание, события которого нужно перекрасить.")
        if not color:
            return self._result("clarification_required", "В какой цвет перекрасить выбранные события?")
        if scope_mode == "unresolved" or scope == "__unresolved__":
            return self._result("clarification_required", "Не смог однозначно определить, какие события нужно перекрасить. Укажите тему или точное название в кавычках.")

        read = self.task_agent.run_with_llm(
            {"action": "get", "schedule_id": schedule_id, "item_type": "event"},
            command=command,
        )
        if not read.get("success"):
            return self._result("error", read.get("message", "Не удалось прочитать события расписания."))
        events = read.get("events", [])

        if scope_mode == "all":
            selected = list(events)
        elif scope_mode == "title_exact":
            expected_title = normalise_text(scope or "")
            selected = [
                item for item in events
                if normalise_text(str(item.get("title", ""))) == expected_title
            ]
        else:
            tokens = self._scope_tokens(scope)
            if not tokens:
                return self._result("clarification_required", "Уточните тему или название событий для перекрашивания.")
            selected = []
            for item in events:
                title = normalise_text(str(item.get("title", "")))
                description = normalise_text(str(item.get("description", "")))
                title_tokens = re.findall(r"[а-яa-z0-9]+", title)
                description_tokens = re.findall(r"[а-яa-z0-9]+", description)
                searchable = title_tokens + description_tokens
                if any(
                    token[:4] == candidate or candidate in token
                    for token in searchable for candidate in tokens
                ):
                    selected.append(item)

        if not selected:
            target = f"«{scope}»" if scope else "выбранной области"
            return self._result("clarification_required", f"Не нашёл событий для перекрашивания в {target}. Ничего не менял.")

        event_ids = list(dict.fromkeys(int(item["id"]) for item in selected))
        updated = self.task_agent.run_with_llm({
            "action": "update_events",
            "schedule_id": schedule_id,
            "event_ids": event_ids,
            "color": color,
        }, command=command)
        if not updated.get("success"):
            return self._result("error", updated.get("message", "Не удалось изменить цвет событий."))

        explanation = self.explanation_agent.run_with_llm({
            "intent": "recolor_events",
            "operation_result": updated,
            "scope": scope,
            "scope_mode": scope_mode,
            "color": color,
        }, command=command)
        message = explanation.get("message") or updated.get("message", "Цвет событий изменён.")
        traces = [
            {"agent": "TaskAgent", "action": "read_events_for_color_filter", "status": "ok"},
            {"agent": "TaskAgent", "action": "update_events_color", "status": "ok", "llm_used": updated.get("llm_used", False)},
            {"agent": "ExplanationAgent", "action": "explain_recolor", "status": "ok", "llm_used": explanation.get("llm_used", False)},
        ]
        return {
            "status": "ok", "success": True,
            "message": message,
            "intent": {
                "intent": "recolor_events", "scope": scope,
                "scope_mode": scope_mode, "color": color, "event_ids": event_ids,
            },
            "agents_called": [item["agent"] for item in traces],
            "agent_results": traces,
            "task_result": updated,
            "explanation_result": explanation,
        }

    @staticmethod
    def _is_delete_all_events_command(command: str) -> bool:
        text = str(command or "").casefold().replace("ё", "е")
        has_delete = re.search(r"\b(удали|удалить|очисти|очистить)\b", text)
        has_all = re.search(r"\b(все|всех)\b", text)
        has_events = re.search(r"\b(события|событий|мероприятия|ивенты)\b", text)
        return bool(has_delete and has_all and has_events)

    @staticmethod
    def _is_read_query(command: str) -> bool:
        text = normalise_text(command).strip()
        return bool(re.match(
            r"^(?:(?:а|и|теперь|кстати)[, ]+)*(?:сколько|како[йяеиего]+|какие|что\s+(?:запланировано|стоит)|перечисли|покажи|проверь\s*,?\s*что)\b", text
        ))

    def _answer_schedule_query(self, command, schedule_id, schedule, history, memory):
        from .read_queries import answer_schedule_query
        # Use the same TaskAgent read contract as planning and mutations.
        if schedule_id is None:
            return None
        # Do not intercept complex analytical questions (e.g. plan optimization).
        if not re.search(r"событи|дедлайн|задач|расписани|цвет|длится|длительност|минут|час|названи|время|день|дни|дней|выходн|запланировано|понедельник|вторник|сред|четверг|пятниц|суббот|воскресень|прогулк", normalise_text(command)):
            return None
        read = self.task_agent.run_with_llm({"action": "get", "schedule_id": schedule_id, "item_type": "all"}, command=command)
        if not read.get("success"):
            return self._result("error", read.get("message", "Не удалось прочитать расписание."))
        items = read.get("items")
        if not isinstance(items, list):
            items = list(read.get("events", [])) + list(read.get("tasks", []))
        message = answer_schedule_query(self, command, items, schedule, history, memory)
        if message is None:
            return None
        trace_event("orchestrator.route_selected", route="read_schedule")
        return {"status": "ok", "success": True, "message": message,
                "intent": {"intent": "list_schedule"}, "agents_called": ["TaskAgent"], "task_result": read}

    @staticmethod
    def _is_standalone_command(command: str) -> bool:
        text = str(command or "").strip().casefold().replace("ё", "е")
        if OrchestratorAgent._is_read_query(command):
            return True
        return bool(re.match(
            r"^(?:(?:а|и|окей|ладно|хорошо|кстати|тогда|слушай|погоди|еще|ещё|теперь)[,!:; ]+)*"
            r"(?:удали|удалить|очисти|очистить|покажи|показать|проверь|проверить|"
            r"создай|создать|добавь|добавить|составь|составить|перенеси|перенести|"
            r"перемести|передвинь|сдвинь|измени|изменить|обнови|обновить|"
            r"забей|отмена|найди|посмотри|мне нужно|нужно закончить|хочу начать|запланируй|запланировать|перераспредели|перегруппируй|перекрась|покрась|окрась|поставь|запиши|переименуй|сделай|повтори)\b",
            text,
        ))

    @classmethod
    def _preparse_explicit_recurring_activity(cls, command: str) -> CommandIntent:
        return cls._normalise_recurring_event_intent(
            CommandIntent(intent="unknown"), command
        )

    @classmethod
    def _normalise_recurring_event_intent(cls, intent: CommandIntent, command: str) -> CommandIntent:
        text = command.casefold().replace("ё", "е")
        number_words = {
            "один": 1, "одна": 1, "одно": 1, "раз": 1,
            "два": 2, "две": 2, "пару": 2, "три": 3,
            "четыре": 4, "пять": 5, "шесть": 6, "семь": 7,
        }
        count_pattern = r"(?P<count>\d+|один|одна|одно|два|две|пару|три|четыре|пять|шесть|семь)"
        frequency = re.search(
            rf"\b{count_pattern}\s*(?:раз(?:а|ов)?\s*)?(?:в|за)\s+недел",
            text,
        )
        workout_count = re.search(rf"\b{count_pattern}\s+трениров\w*\s+(?:в|за)\s+недел", text)
        activity_count = re.search(rf"\b{count_pattern}\s+трениров\w*", text)
        thrice = re.search(r"\b(один|два|три)жды\s+в\s+недел", text)
        recurring_words = any(
            token in text
            for token in (
                "еженедельно", "каждую неделю", "каждой неделе", "каждую недел",
                "в начале недели", "в середине недели", "в конце недели",
                "по неделе", "разбросай по неделе", "распредели по неделе",
            )
        )
        activity_words = (
            "трениров", "спорт", "йог", "пробеж", "плаван", "заняти",
            "встреч", "урок", "практик", "репетитор", "футбол", "баскетбол",
            "учеб", "работ", "событи", "мероприяти",
        )
        is_activity = any(token in text for token in activity_words)
        explicit_days = cls._extract_weekday_indices(text)
        weekly_activity_count = activity_count and "недел" in text
        multiple_named_days = len(explicit_days) >= 2 and is_activity
        grouped_weekdays = bool(re.search(
            r"\b(?:каждый день|ежедневно|во все дни|все дни недели|во все будние дни|все будние дни|по будням|каждый будний день|каждые будни|в будние дни|по выходным|каждые выходные|в выходные дни|на выходных)\b",
            text,
        ))
        if not is_activity or not (
            frequency or workout_count or thrice or recurring_words
            or weekly_activity_count or multiple_named_days or grouped_weekdays
        ):
            return intent

        matched = frequency or workout_count or (
            activity_count if weekly_activity_count or multiple_named_days else None
        )
        if matched:
            raw_count = matched.group("count")
            sessions = int(raw_count) if raw_count.isdigit() else number_words[raw_count]
        elif thrice:
            sessions = {"один": 1, "два": 2, "три": 3}[thrice.group(1)]
        elif explicit_days:
            sessions = len(explicit_days)
        elif intent.sessions_per_week is not None:
            sessions = intent.sessions_per_week
        else:
            sessions = 1

        sessions = min(7, max(1, int(sessions)))
        title = cls._event_title_from_command(command)
        days = cls._extract_weekday_indices(text)
        return intent.model_copy(update={
            "intent": "create_event",
            "title": title,
            "sessions_per_week": sessions,
            "days_of_week": days or intent.days_of_week,
            "deadline": None,
            "priority": None,
            "status": None,
            "task_id": None,
        })

    @classmethod
    def _extract_weekday_indices(cls, text: str) -> list[int]:
        return extract_weekday_indices(text)

    @classmethod
    def _ordinal_weekday_selection(cls, text: str, sessions: int) -> list[int] | None:
        normalized = text.casefold().replace("ё", "е")
        has_beginning = "начале" in normalized or "начало недели" in normalized
        has_middle = "середине" in normalized or "середина недели" in normalized
        has_end = "конце" in normalized or "конец недели" in normalized
        if sessions == 3 and has_beginning and has_middle and has_end:
            # Неделя циклична: оставляем день отдыха на стыке субботы и понедельника.
            return [0, 3, 5]
        if sessions == 2 and has_beginning and has_end:
            return [1, 5]
        if sessions == 1 and has_middle:
            return [3]
        return None

    @classmethod
    def _latest_weekday_selection(
        cls, history: list[dict[str, str]], sessions: int
    ) -> list[int] | None:
        for message in reversed(history):
            if message.get("role") != "user":
                continue
            days = cls._extract_weekday_indices(message.get("content", ""))
            if len(days) == sessions:
                return days
        return None

    @staticmethod
    def _has_explicit_event_time(text: str) -> bool:
        value = str(text or "").strip()
        return parse_time_range(value) is not None or parse_single_time(value) is not None

    @staticmethod
    def _has_explicit_duration(text: str) -> bool:
        normalized = text.casefold().replace("ё", "е")
        return bool(
            re.search(r"\b(?:на|по|длительностью|длительность)\s+\d{1,3}\s*(?:минут|мин)\b", normalized)
            or re.search(r"\b(?:на|по|длительностью|длительность)\s+\d+(?:[.,]\d+)?\s*(?:час|часа|часов|ч)\b", normalized)
            or re.search(r"\b\d{1,3}\s*(?:минут|мин)\b", normalized)
            or re.search(r"\b\d+(?:[.,]\d+)?\s*(?:час|часа|часов)\b", normalized)
            or any(phrase in normalized for phrase in ("полтора часа", "полчаса", "два часа", "три часа", "час"))
        )

    @classmethod
    def _compose_recurring_event_context(
        cls,
        command: str,
        history: list[dict[str, str]],
        *,
        base_request: str | None = None,
    ) -> str:
        user_messages = [
            str(item.get("content", ""))
            for item in history
            if item.get("role") == "user" and item.get("content")
        ]
        parts = [base_request] if base_request else []
        clean_command = command.strip()
        if re.fullmatch(r"\d{1,2}(?::\d{2})?", clean_command):
            value = clean_command
            if ":" not in value:
                value = f"{int(value):02d}:00"
            parts.append(f"в {value}")
        else:
            parts.append(command)

        if not cls._extract_weekday_indices(command):
            for value in reversed(user_messages):
                if cls._extract_weekday_indices(value):
                    parts.append(value)
                    break

        if not cls._has_explicit_event_time(command):
            time_hints = (
                "в районе обеда", "около обеда", "в обед", "днем", "днём",
                "в районе дня", "около полудня", "после обеда", "ближе к вечеру",
                "чуть позже", "попозже", "чуть пораньше", "немного раньше",
                "вечером", "утром", "с утра", "на твое усмотрение", "на твоё усмотрение",
            )
            for value in reversed(user_messages):
                if cls._has_explicit_event_time(value) or any(token in value.casefold() for token in time_hints):
                    parts.append(value)
                    break

        if not cls._has_explicit_duration(command):
            for value in reversed(user_messages):
                if cls._has_explicit_duration(value):
                    parts.append(value)
                    break

        unique_parts: list[str] = []
        for part in parts:
            if part and part not in unique_parts:
                unique_parts.append(part)
        return " ".join(unique_parts)

    @classmethod
    def _pending_recurring_request(cls, history: list[dict[str, str]]) -> str | None:
        last_assistant = next(
            (item.get("content", "") for item in reversed(history) if item.get("role") == "assistant"),
            "",
        ).casefold()
        pending_markers = (
            "уточните", "уточни", "в какое время", "какие конкретно дни",
            "укажите время", "укажите дни", "как часто", "на какие дни",
            "регулярные тренировки", "одноразовое событие", "начало каждой тренировки",
        )
        if any(marker in last_assistant for marker in ("не удалось обработать команду", "http 403", "permissiondenied")):
            return None
        if not any(marker in last_assistant for marker in pending_markers):
            return None

        for item in reversed(history):
            if item.get("role") != "user":
                continue
            text = item.get("content", "")
            candidate = cls._preparse_explicit_recurring_activity(text)
            if candidate.intent == "create_event":
                return text
        return None

    @staticmethod
    def _event_title_from_command(command: str) -> str:
        text = normalise_text(command)
        known = (
            ("трениров", "Тренировка"),
            ("пробеж", "Пробежка"),
            ("йог", "Йога"),
            ("встреч", "Встреча"),
            ("заняти", "Занятие"),
            ("учеб", "Учёба"),
            ("работ", "Работа"),
            ("спорт", "Спорт"),
            ("урок", "Урок"),
            ("практик", "Практика"),
        )
        for token, title in known:
            if token in text:
                return title
        explicit_title = extract_event_title(command)
        if explicit_title:
            return {"чтения": "Чтение"}.get(normalise_text(explicit_title), explicit_title[:160])
        return "Событие"

    @classmethod
    def _build_event_records(
        cls, intent: CommandIntent, command: str, schedule: dict[str, Any]
    ) -> list[dict[str, Any]]:
        period = schedule.get("period", "Week") if isinstance(schedule, dict) else "Week"
        if period == "Day":
            raise ValueError("Это расписание рассчитано на один день. Для повторяющихся тренировок выберите расписание на неделю.")
        if period not in {"Week", "Month"}:
            raise ValueError("Не удалось определить период выбранного расписания.")

        text = command.casefold()
        sessions = intent.sessions_per_week or 1
        sessions = max(1, min(7, int(sessions)))
        aliases = {
            "понедельник": 0, "понедельника": 0, "пн": 0,
            "вторник": 1, "вторника": 1, "вт": 1,
            "среда": 2, "среду": 2, "среды": 2, "ср": 2,
            "четверг": 3, "четверга": 3, "чт": 3,
            "пятница": 4, "пятницу": 4, "пятницы": 4, "пт": 4,
            "суббота": 5, "субботу": 5, "сб": 5,
            "воскресенье": 6, "воскресенья": 6, "воскресенью": 6,
            "воскресеньям": 6, "вс": 6, "вск": 6, "вскр": 6,
        }
        explicit_days = cls._extract_weekday_indices(command)
        recurring_language = bool(re.search(
            r"\b(?:каждый день|ежедневно|по будням|в будни|во все будние дни|"
            r"по выходным|в выходные|\d+\s*раз(?:а|ов)?\s+в\s+недел)\b",
            normalise_text(command),
        ))
        explicit_single_event = bool(re.search(
            r"\b(?:создай|создать|добавь|добавить)\b.{0,50}\bсобыти\w*\b",
            normalise_text(command),
        ))
        if ("трениров" in normalise_text(command) and sessions == 1
                and explicit_single_event and not recurring_language
                and parse_time_range(command) is None and not cls._has_explicit_duration(command)):
            raise ValueError("Сколько времени будет длиться тренировка? Например, 1 час или 90 минут.")
        # A one-off event without a weekday must not silently land on Monday.
        if (not explicit_days and not intent.days_of_week and sessions == 1
                and explicit_single_event and not recurring_language):
            raise ValueError("На какой день недели поставить это событие?")
        # Explicit calendar wording always outranks model-generated weekday indices.
        approved_days = explicit_days or intent.days_of_week
        if approved_days:
            chosen_days = sorted(set(int(day) for day in approved_days))
            if any(day < 0 or day > 6 for day in chosen_days):
                raise ValueError("В днях недели есть недопустимое значение.")
            has_group_days = bool(re.search(
                r"\b(?:каждый день|ежедневно|во все дни|все дни недели|во все будние дни|все будние дни|по будням|каждый будний день|каждые будни|в будние дни|по выходным|каждые выходные|в выходные дни|на выходных)\b",
                normalise_text(command),
            ))
            if has_group_days:
                explicit_frequency = re.search(
                    r"\b(?P<count>\d+|один|одна|одно|два|две|пару|три|четыре|пять|шесть|семь)\s*(?:раз(?:а|ов)?\s*)?(?:в|за)\s+недел",
                    normalise_text(command),
                )
                if explicit_frequency and sessions != len(chosen_days):
                    raise ValueError(
                        f"Указано {sessions} занятий в неделю, но выражение «{command.strip()}» задаёт {len(chosen_days)} дней. "
                        "Уточните, нужно ли распределить занятия по всем этим дням или выбрать конкретные дни."
                    )
                sessions = len(chosen_days)
            elif len(chosen_days) != sessions:
                raise ValueError(
                    f"Выбрано {len(chosen_days)} дней недели для {sessions} занятий. "
                    "Укажите ровно столько разных дней, сколько тренировок нужно добавить."
                )
        else:
            # Равномерно размещаем занятия на кольце из семи дней,
            # а не на отрезке Пн–Вс: это исключает искусственное соседство Вс и Пн.
            chosen_days = [(index * 7) // sessions for index in range(sessions)]

        start = None
        end = None
        explicit_range = parse_time_range(command)
        text_normalized = normalise_text(command)
        if explicit_range:
            start, end = explicit_range
        else:
            # Natural-language periods from the user outrank times guessed by the LLM.
            if any(token in text_normalized for token in (
                "чуть позже", "немного позже", "попозже", "чуть попозже",
            )):
                start = 13 * 60
            elif "после обеда" in text_normalized:
                start = 14 * 60
            elif any(token in text_normalized for token in ("чуть пораньше", "немного раньше", "пораньше")):
                start = 11 * 60
            elif any(token in text_normalized for token in ("ближе к вечеру", "во второй половине дня")):
                start = 16 * 60
            elif any(token in text_normalized for token in (
                "в районе дня", "в районе обеда", "около обеда", "около полудня",
                "в обед", "днем", "днём", "дневное время", "середине дня",
            )):
                start = 12 * 60
            elif any(token in text_normalized for token in ("раннего утра", "ранним утром", "рано утром", "раннее утро")):
                start = 6 * 60
            elif any(token in text_normalized for token in ("утром", "с утра")):
                start = 9 * 60
            elif "поздно вечером" in text_normalized:
                start = 20 * 60
            elif any(token in text_normalized for token in ("вечером", "вечернее время")):
                start = 18 * 60
            elif "ночью" in text_normalized:
                start = 0
            elif any(token in text_normalized for token in ("на твое усмотрение", "на твоё усмотрение", "как обычно")):
                start = 12 * 60

            # Exact user-entered clock time is next in priority; model suggestions are last.
            if start is None:
                start = parse_single_time(command)
            if start is None:
                start = parse_single_time(intent.event_start_time or "")
            if start is None and ("трениров" in text_normalized or "спорт" in text_normalized):
                start = 12 * 60
            if start is None:
                raise ValueError(
                    "Во сколько поставить событие? «В районе обеда» считаю временем около 12:00; можно назвать точное время."
                )

            # Trust duration only when it was explicitly given by the user.
            duration = parse_duration_minutes(command, default=60)
            end = start + duration
        if not (0 <= start < end <= 1440):
            raise ValueError("Укажите корректный интервал тренировки в пределах одного дня.")

        days = [week * 7 + day for week in range(4 if period == "Month" else 1) for day in chosen_days]
        if period == "Month" and max(days, default=0) >= 28:
            raise ValueError("Частота тренировок не помещается в выбранный месячный период.")

        title = (intent.title or cls._event_title_from_command(command)).strip()
        if "трениров" in text:
            title = "Тренировка"
        return [
            {
                "title": title,
                "description": "Повторяется каждую неделю" if period == "Week" else "Повторяется каждую неделю в рамках периода",
                "day_index": day,
                "start_time_in_minutes": day * 1440 + start,
                "end_time_in_minutes": day * 1440 + end,
                **({"color": intent.color} if intent.color else {}),
            }
            for day in days
        ]

    @staticmethod
    def _duration_from_command(text: str) -> int:
        return parse_duration_minutes(text)

    @classmethod
    def _format_created_events(cls, events: list[dict[str, Any]], schedule: dict[str, Any]) -> str:
        if not events:
            return "Не удалось добавить события в расписание."
        period = schedule.get("period", "Week") if isinstance(schedule, dict) else "Week"
        labels = cls.WEEKDAYS
        details = []
        for event in events:
            day = int(event.get("day_index", 0))
            start = int(event.get("start_time_in_minutes", 0)) % 1440
            end_absolute = int(event.get("end_time_in_minutes", 0))
            end_local = end_absolute % 1440
            end_label = "24:00" if end_local == 0 and end_absolute > int(event.get("start_time_in_minutes", 0)) else f"{end_local // 60:02d}:{end_local % 60:02d}"
            if period == "Month":
                week_number, weekday = divmod(day, 7)
                day_label = f"{labels[weekday]}, неделя {week_number + 1}"
            else:
                day_label = labels[day % 7]
            details.append(f"{day_label} {start // 60:02d}:{start % 60:02d}–{end_label}")
        title = events[0].get("title", "Событие")
        if period == "Week":
            cadence = "в неделю. Они будут повторяться в недельном расписании"
        else:
            weekly_count = max(1, len(events) // 4)
            cadence = (
                f"за четыре недели: частота — {weekly_count} "
                f"{cls._plural_ru(weekly_count, ('занятие', 'занятия', 'занятий'))} в неделю"
            )
        return (
            f"Добавил «{title}»: " + "; ".join(details) +
            f". Всего {len(events)} {cls._plural_ru(len(events), ('занятие', 'занятия', 'занятий'))} {cadence}. "
            "Это события с временем, а не дедлайны."
        )

    def _get_schedule_items(self, state: OrchestratorState) -> dict[str, Any]:
        schedule_id = state.get("schedule_id")
        if schedule_id is None:
            return {
                "task_result": {"success": False, "message": "Для планирования выберите расписание."},
                "status": "clarification_required",
                "message": "Сначала выберите расписание, для которого нужно построить план.",
            }

        result = self.task_agent.run_with_llm({
            "action": "get",
            "schedule_id": schedule_id,
            "item_type": "all",
        }, command=state["command"])
        return {
            "task_result": result,
            "agent_results": [{
                "agent": "TaskAgent",
                "action": "get",
                "status": "ok" if result.get("success") else "error",
            }],
        }

    def _run_planner(self, state: OrchestratorState) -> dict[str, Any]:
        context = self._planning_context(state)
        result = self.planner_agent.run_with_llm(context, command=state["command"])
        return {
            "planner_result": result,
            "agent_results": [{"agent": "PlannerAgent", "action": "plan", "status": result.get("status", "unknown")}],
        }

    def _run_conflict(self, state: OrchestratorState) -> dict[str, Any]:
        context = {
            **self._planning_context(state),
            "planner_result": state.get("planner_result", {}),
        }
        result = self.conflict_agent.run_with_llm(context, command=state["command"])
        return {
            "conflict_result": result,
            "agent_results": [{"agent": "ConflictAgent", "action": "check", "status": result.get("status", "unknown")}],
        }

    def _run_explanation(self, state: OrchestratorState) -> dict[str, Any]:
        context = {
            **self._planning_context(state),
            "planner_result": state.get("planner_result", {}),
            "conflict_result": state.get("conflict_result", {}),
        }
        result = self.explanation_agent.run_with_llm(context, command=state["command"])
        return {
            "explanation_result": result,
            "agent_results": [{"agent": "ExplanationAgent", "action": "explain", "status": result.get("status", "unknown")}],
        }

    def _finish_without_agent(self, state: OrchestratorState) -> dict[str, Any]:
        intent = state.get("intent")
        if intent is None:
            return {"status": "error", "message": "Не удалось определить намерение."}

        if intent.intent == "clarify":
            return {
                "status": "clarification_required",
                "message": intent.clarification_question or "Уточните, пожалуйста, что именно нужно сделать.",
            }
        if intent.intent == "unknown":
            return {
                "status": "unknown",
                "message": (
                    "Пока я умею работать с задачами, показывать расписание, "
                    "запускать планирование дня и проверять загруженность."
                ),
            }

        task_result = state.get("task_result", {})
        return {
            "status": state.get("status", "error"),
            "message": state.get("message") or task_result.get("message") or "Не удалось получить данные.",
        }

    def _finish_planning(self, state: OrchestratorState) -> dict[str, Any]:
        planner = state.get("planner_result", {})
        conflict = state.get("conflict_result", {})
        explanation = state.get("explanation_result", {})
        if planner.get("status") == "error":
            return {"status": "error", "message": planner.get("message", "PlannerAgent завершился с ошибкой.")}
        if conflict.get("status") == "error":
            return {"status": "error", "message": "Не удалось завершить проверку конфликтов расписания."}
        if not conflict.get("is_valid", True):
            status = "conflict"
        elif planner.get("status") == "needs_input":
            status = "needs_input"
        else:
            status = "ok"
        message = explanation.get("message") or planner.get("message") or "Проверка завершена."
        return {"status": status, "message": message}

    def _planning_context(self, state: OrchestratorState) -> dict[str, Any]:
        result = state.get("task_result", {})
        now = self._local_now()
        return {
            "intent": state["intent"].intent,
            "command": state["command"],
            "schedule_id": state.get("schedule_id"),
            "schedule": state.get("schedule_meta", {}),
            "schedule_snapshot": state.get("schedule_snapshot", {}),
            "items": result.get("items", []),
            "tasks": result.get("tasks", []),
            "events": result.get("events", []),
            "today": now.date().isoformat(),
            "current_time_minutes": now.hour * 60 + now.minute,
            "schedule_version_context": state.get("schedule_version_context", {}),
            "memory_context": state.get("memory_context", {}),
        }

    @staticmethod
    def _schedule_snapshot_for_context(schedule: dict[str, Any], limit: int = 80) -> dict[str, Any]:
        """Small factual view of the selected schedule for agent reasoning.

        The JSON/SQLite store remains authoritative; this snapshot is only context,
        never a replacement for a tool read before mutations.
        """
        if not isinstance(schedule, dict):
            return {}
        events = []
        for item in schedule.get("events", [])[:limit]:
            if not isinstance(item, dict):
                continue
            events.append({
                "id": item.get("id"),
                "type": item.get("type", "event"),
                "title": str(item.get("title", "Без названия"))[:120],
                "description": str(item.get("description", ""))[:180],
                "day_index": item.get("day_index"),
                "start_time_in_minutes": item.get("start_time_in_minutes"),
                "end_time_in_minutes": item.get("end_time_in_minutes"),
                "deadline": item.get("deadline"),
                "color": item.get("color"),
                "status": item.get("status"),
            })
        return {
            "id": schedule.get("id"),
            "name": schedule.get("name"),
            "period": schedule.get("period", "Week"),
            "items_count": len(schedule.get("events", [])),
            "items": events,
            "truncated": len(schedule.get("events", [])) > limit,
        }

    @staticmethod
    def _normalise_chat_history(value: Any) -> list[dict[str, str]]:
        if not isinstance(value, list):
            return []
        result: list[dict[str, str]] = []
        for item in value[-32:]:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = item.get("content")
            if role not in {"user", "assistant", "system"} or not isinstance(content, str):
                continue
            result.append({"role": role, "content": content[:1600]})
        return result

    @staticmethod
    def _plural_ru(number: int, forms: tuple[str, str, str]) -> str:
        number = abs(int(number))
        last_two = number % 100
        last = number % 10
        if 11 <= last_two <= 14:
            return forms[2]
        if last == 1:
            return forms[0]
        if 2 <= last <= 4:
            return forms[1]
        return forms[2]

    @staticmethod
    def _schedule_meta(value: Any) -> dict[str, Any]:
        if not isinstance(value, dict):
            return {}
        return {
            key: value[key]
            for key in ("id", "name", "period")
            if key in value
        }

    @staticmethod
    def _parse_schedule_id(value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool):
            return None
        try:
            result = int(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if result <= 0 or (isinstance(value, float) and not value.is_integer()):
            return None
        return result

    @staticmethod
    def _local_now() -> datetime:
        timezone_name = os.getenv("SECRETARY_TIMEZONE", "Europe/Amsterdam")
        try:
            return datetime.now(ZoneInfo(timezone_name))
        except ZoneInfoNotFoundError:
            return datetime.now().astimezone()

    @staticmethod
    def _is_retryable_llm_error(exc: Exception) -> bool:
        name = type(exc).__name__.casefold()
        message = str(exc).casefold()
        if any(token in message for token in ("403", "forbidden", "permission denied", "unauthorized", "invalid api key")):
            return False
        retry_tokens = (
            "timeout", "timed out", "connection", "connecterror", "network", "temporarily unavailable",
            "temporary failure", "server disconnected", "connection reset", "connection refused",
            "429", "502", "503", "504", "rate limit", "overloaded", "service unavailable",
        )
        return any(token in name or token in message for token in retry_tokens)

    @staticmethod
    def _result(status: str, message: str) -> dict[str, Any]:
        return {
            "status": status,
            "success": status == "ok",
            "message": message,
            "agents_called": [],
            "agent_results": [],
        }
