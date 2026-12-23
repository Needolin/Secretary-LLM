from __future__ import annotations

import json
import os
from typing import Any, Callable, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field

from Application.Agents.common.runtime import AgentRuntimeError, create_agent_llm, run_tool_once
from Application.Agents.common.contracts import make_agent_task
from Application.Agents.common.observability import trace_event
from Application.Agents.TaskAgent.prompts import SYSTEM_PROMPT
from Application.Database import database


class EventOperationArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=160)
    description: str = Field(default="", max_length=500)
    day_index: int = Field(ge=0, le=27)
    start_time_in_minutes: int = Field(ge=0)
    end_time_in_minutes: int = Field(gt=0)
    color: str | None = None


class EventMoveArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: int = Field(ge=1)
    target_day_index: int = Field(ge=0, le=27)
    expected_day_index: int = Field(ge=0, le=27)
    expected_start_time_in_minutes: int | None = Field(default=None, ge=0)
    expected_end_time_in_minutes: int | None = Field(default=None, ge=0)


class EventColorAssignment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    event_id: int = Field(ge=1)
    color: str = Field(min_length=1, max_length=16)


class TaskOperationArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal[
        "get", "create", "create_tasks", "create_items", "create_events", "replace_recurring_events",
        "update", "update_event", "update_events", "move_event", "move_events", "delete", "delete_event", "delete_all_events"
    ]
    schedule_id: int | None = Field(default=None, ge=1)
    item_type: Literal["task", "event", "all"] | None = None
    task_id: int | None = Field(default=None, ge=1)
    event_id: int | None = Field(default=None, ge=1)
    target_day_index: int | None = Field(default=None, ge=0, le=27)
    title: str | None = None
    description: str | None = None
    deadline: str | None = None
    priority: Literal["low", "medium", "high"] | None = None
    status: Literal["pending", "in_progress", "completed"] | None = None
    day_index: int | None = Field(default=None, ge=0, le=27)
    start_time_in_minutes: int | None = Field(default=None, ge=0)
    end_time_in_minutes: int | None = Field(default=None, ge=0)
    estimated_duration_minutes: int | None = Field(default=None, ge=1, le=1440)
    color: str | None = None
    tasks: list[dict[str, Any]] | None = None
    events: list[EventOperationArgs] | None = None
    moves: list[EventMoveArgs] | None = None
    replace_title: str | None = None
    replace_titles: list[str] | None = None
    event_ids: list[int] | None = None
    color_assignments: list[EventColorAssignment] | None = None


class ApprovedOperationArgs(BaseModel):
    """The operation is already validated by the orchestrator and bound in Python."""
    model_config = ConfigDict(extra="forbid")
    execute: Literal[True] = Field(description="Подтвердить выполнение переданной утверждённой операции.")


class TaskAgent:
    """Читает любые элементы расписаний и управляет задачами.

    Поддерживаемые действия:
      - get: получить задачи, события или все элементы;
      - create/update/delete: управлять задачами и дедлайнами;
      - create_events: атомарно добавить пакет событий в расписание;
      - move_events: атомарно перенести пакет событий по утверждённому плану.
    """

    ITEM_TYPES = {"task", "event", "all"}
    TASK_FIELDS = {
        "title",
        "description",
        "deadline",
        "priority",
        "status",
        "day_index",
        "start_time_in_minutes",
        "end_time_in_minutes",
        "estimated_duration_minutes",
        "color",
    }

    def __init__(self, theme_id_file: str | None = None, *, enable_llm: bool = True) -> None:
        self.theme_id_file = theme_id_file
        self.enable_llm = enable_llm
        self._llm = None

    def run(self, data: dict[str, Any]) -> dict[str, Any]:
        """Выполняет запрос TaskAgent и возвращает единообразный словарь-ответ."""
        if not isinstance(data, dict):
            return self._error("Запрос должен быть JSON-объектом.")

        action = data.get("action")
        if not isinstance(action, str) or not action.strip():
            return self._error("Не указано действие: get, create, create_events, replace_recurring_events, update или delete.")
        action = action.strip().lower()

        handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "get": self._get_items,
            "create": self._create_task,
            "create_tasks": self._create_tasks,
            "create_items": self._create_items,
            "create_events": self._create_events,
            "replace_recurring_events": self._replace_recurring_events,
            "update": self._update_task,
            "update_event": self._update_event,
            "update_events": self._update_events,
            "move_event": self._move_event,
            "move_events": self._move_events,
            "delete": self._delete_task,
            "delete_event": self._delete_event,
            "delete_all_events": self._delete_all_events,
        }
        handler = handlers.get(action)
        if handler is None:
            return self._error(
                f"Неизвестное действие: {action}. Используйте get, create, create_events, update или delete; move_events — для пакетного переноса."
            )

        trace_event(
            "agent.operation.started", agent="TaskAgent", action=action,
            schedule_id=data.get("schedule_id"), task_id=data.get("task_id"),
            event_id=data.get("event_id"), item_type=data.get("item_type"),
        )
        try:
            result = handler(data)
            trace_event(
                "agent.operation.completed", agent="TaskAgent", action=action,
                success=bool(result.get("success")), status=result.get("status"),
                message=result.get("message"),
                item_id=(result.get("task") or result.get("event") or {}).get("id")
                if isinstance(result.get("task") or result.get("event"), dict) else None,
                created_count=result.get("created_count"),
                updated_count=result.get("updated_count"),
                deleted_count=result.get("deleted_count"),
            )
            return result
        except ValueError as exc:
            trace_event("agent.operation.rejected", agent="TaskAgent", action=action, error_type=type(exc).__name__, error=str(exc))
            return self._error(str(exc))
        except (RuntimeError, OSError) as exc:
            trace_event("agent.operation.failed", agent="TaskAgent", action=action, error_type=type(exc).__name__, error=str(exc))
            print(f"[TaskAgent] {type(exc).__name__}: {exc}")
            return self._error(f"Ошибка хранилища данных: {exc}")
        except Exception as exc:
            import traceback
            trace_event("agent.operation.failed", agent="TaskAgent", action=action, error_type=type(exc).__name__, error=str(exc), traceback=traceback.format_exc())
            print(f"[TaskAgent] {type(exc).__name__}: {exc}")
            return self._error("Не удалось выполнить операцию. Подробности есть в консоли.")

    def preview_operation_plan(self, schedule_id, expected_events, operations):
        """Read-only prepare stage, independent of the model's tool syntax."""
        from Application.Database import database
        return database.preview_calendar_operations(schedule_id,expected_events,operations)

    def commit_operation_plan(self, schedule_id, expected_events, operations):
        """Execute the validated typed plan in a single transaction."""
        from Application.Database import database
        trace_event("agent.operation.started", agent="TaskAgent", action="atomic_plan", schedule_id=schedule_id)
        receipts=database.commit_calendar_operations(schedule_id,expected_events,operations)
        trace_event("agent.operation.completed", agent="TaskAgent", action="atomic_plan", schedule_id=schedule_id, success=True, operation_count=len(receipts))
        return receipts

    def run_with_llm(self, data: dict[str, Any], command: str = "") -> dict[str, Any]:
        trace_event(
            "agent.input_received", agent="TaskAgent", command=command,
            payload=data,
        )
        if not self.enable_llm:
            return self.run(data)
        mode = os.getenv("SECRETARY_TASK_TOOL_MODE", "compact").strip().lower()
        if mode == "direct":
            trace_event("agent.direct_execution", agent="TaskAgent", action=data.get("action"))
            return {**self.run(data), "llm_used": False, "execution_mode": "direct"}
        if mode not in {"compact", "legacy"}:
            return self._error("SECRETARY_TASK_TOOL_MODE должен быть compact, legacy или direct.")

        executed_result: dict[str, Any] | None = None
        def execute_once() -> dict[str, Any]:
            nonlocal executed_result
            if executed_result is None:
                executed_result = self.run(data)
            return executed_result

        try:
            from langchain_core.tools import StructuredTool

            def execute_task_operation(**arguments: Any) -> dict[str, Any]:
                expected_action = data.get("action")
                if arguments.get("action") != expected_action:
                    raise ValueError("TaskAgent получил действие, отличное от разрешённого оркестратором.")
                if arguments.get("schedule_id") != data.get("schedule_id"):
                    raise ValueError("TaskAgent получил чужой или некорректный schedule_id.")

                for field in (
                    "task_id", "event_id", "event_ids", "target_day_index", "replace_title",
                    "replace_titles", "moves", "color_assignments", *self.TASK_FIELDS, "item_type",
                ):
                    generated = arguments.get(field)
                    trusted = data.get(field)
                    if generated != trusted:
                        raise ValueError(f"Модель изменила или пропустила утверждённое поле {field}.")
                if arguments.get("tasks") != data.get("tasks"):
                    raise ValueError("Модель изменила утверждённые задачи.")
                if data.get("events") is not None and arguments.get("events") != data.get("events"):
                    raise ValueError("Модель изменила утверждённые события.")
                if data.get("replace_title") is not None and arguments.get("replace_title") != data.get("replace_title"):
                    raise ValueError("Модель изменила название заменяемой серии.")
                if data.get("replace_titles") is not None and arguments.get("replace_titles") != data.get("replace_titles"):
                    raise ValueError("Модель изменила список названий заменяемых серий.")
                return execute_once()

            compact = mode == "compact"
            def execute_approved_operation(execute: bool) -> dict[str, Any]:
                if execute is not True:
                    raise ValueError("Не подтверждена утверждённая операция.")
                return execute_once()

            tool = StructuredTool.from_function(
                func=execute_approved_operation if compact else execute_task_operation,
                name="execute_task_operation",
                description="Выполнить разрешённое действие: прочитать расписание, создать или изменить задачу, добавить события либо атомарно заменить существующую повторяющуюся серию с тем же названием.",
                args_schema=ApprovedOperationArgs if compact else TaskOperationArgs,
            )
            context = make_agent_task(
                instruction=("Вызови execute_task_operation ровно один раз с execute=true. Параметры операции уже связаны с инструментом в Python; не копируй их в аргументы." if compact else "Выполни одну утверждённую операцию с задачами или событиями расписания через execute_task_operation."),
                user_request=command,
                context={"approved_action": data.get("action")} if compact else {"approved_operation": data},
                constraints=[
                    ("Единственный аргумент execute=true; операция и данные неизменяемы." if compact else "Сохраняй action, schedule_id, ID, события и переданные поля точно как в approved_operation."),
                    "Не обращайся к JSON/SQLite напрямую; изменение выполняется только инструментом.",
                ],
                expected_output="Структурированный результат операции TaskAgent.",
            )
            result = run_tool_once(
                llm=self._get_llm(),
                tool=tool,
                system_prompt=("Ты TaskAgent. Выполни один вызов предоставленного инструмента с execute=true. Не изменяй операцию и не передавай другие аргументы. Не отвечай текстом." if compact else SYSTEM_PROMPT),
                user_content=json.dumps(context, ensure_ascii=False),
                args_schema=ApprovedOperationArgs if compact else TaskOperationArgs,
                agent_name="task",
            )
            if not isinstance(result, dict):
                raise AgentRuntimeError("Инструмент TaskAgent вернул неожиданный тип результата.")
            return {**result, "llm_used": True}
        except Exception as exc:
            import traceback
            trace_event(
                "agent.llm_fallback", agent="TaskAgent", action=data.get("action"),
                schedule_id=data.get("schedule_id"), error_type=type(exc).__name__,
                error=str(exc), traceback=traceback.format_exc(), fallback="deterministic",
            )
            result = execute_once()
            print(f"[{self.__class__.__name__}] LLM fallback: {type(exc).__name__}: {exc}")
            return {**result, "llm_used": False, "fallback": "deterministic", "agent_error": type(exc).__name__}

    def _get_llm(self):
        if self._llm is None:
            self._llm = create_agent_llm("task")
        return self._llm


    def _get_items(self, data: dict[str, Any]) -> dict[str, Any]:
        schedule_id = self._schedule_id(data, required=False)
        raw_item_type = data.get("item_type", "all")
        if not isinstance(raw_item_type, str):
            raise ValueError("item_type должен быть строкой: task, event или all.")
        item_type = raw_item_type.strip().lower()
        if item_type not in self.ITEM_TYPES:
            raise ValueError("item_type должен быть task, event или all.")

        explicit_type = self._explicit_element_type(data)
        has_element_id = self._has_element_id(data)

        if has_element_id and schedule_id is None:
            raise ValueError("Для получения одного элемента укажите schedule_id.")
        if explicit_type is not None and item_type not in {"all", explicit_type}:
            raise ValueError(
                f"ID типа {explicit_type} не соответствует item_type='{item_type}'."
            )

        query_type = explicit_type or item_type
        items = database.get_schedule_items(
            schedule_id=schedule_id,
            item_type=query_type,
        )

        if query_type != "task" and any(
            data.get(field) is not None for field in ("priority", "status")
        ):
            raise ValueError("Фильтры priority и status доступны только для item_type='task'.")
        if query_type == "task":
            items = self._filter_tasks(items, data)

        if has_element_id:
            item_id = self._element_id(data)
            item = next((entry for entry in items if self._same_id(entry.get("id"), item_id)), None)
            if item is None:
                kind = explicit_type or (item_type if item_type != "all" else "элемент")
                raise ValueError(
                    f"{kind.capitalize()} с ID {item_id} не найден(а)"
                    + (f" в расписании {schedule_id}." if schedule_id is not None else ".")
                )
            return self._items_response([item], item_type=query_type, schedule_id=schedule_id, single=True)

        return self._items_response(items, item_type=item_type, schedule_id=schedule_id)

    @staticmethod
    def _items_response(
        items: Sequence[dict[str, Any]],
        *,
        item_type: str,
        schedule_id: int | None,
        single: bool = False,
    ) -> dict[str, Any]:
        tasks = [item for item in items if item.get("type") == "task"]
        events = [item for item in items if item.get("type", "event") == "event"]
        result: dict[str, Any] = {
            "success": True,
            "item_type": item_type,
            "schedule_id": schedule_id,
            "items": items,
            "tasks": tasks,
            "events": events,
            "count": len(items),
        }
        if single and items:
            result["item"] = items[0]
            if items[0].get("type") == "task":
                result["task"] = items[0]
            else:
                result["event"] = items[0]
        return result

    @staticmethod
    def _filter_tasks(items: Sequence[dict[str, Any]], data: dict[str, Any]) -> Sequence[dict[str, Any]]:
        priority = data.get("priority")
        status = data.get("status")

        if priority is not None and (
            not isinstance(priority, str) or priority not in database.VALID_PRIORITIES
        ):
            raise ValueError("Приоритет должен быть low, medium или high.")
        if status is not None and (
            not isinstance(status, str) or status not in database.VALID_STATUSES
        ):
            raise ValueError("Статус должен быть pending, in_progress или completed.")

        if priority is not None:
            items = [item for item in items if item.get("priority", "medium") == priority]
        if status is not None:
            items = [item for item in items if item.get("status", "pending") == status]
        return items


    def _create_events(self, data: dict[str, Any]) -> dict[str, Any]:
        self._reject_unknown_fields(data, {"action", "schedule_id", "events"})
        schedule_id = self._schedule_id(data)
        events = data.get("events")
        if not isinstance(events, list) or not events:
            raise ValueError("Не переданы события для добавления.")
        schedule = database.get_schedule(schedule_id)
        existing = [
            item for item in schedule.get("events", [])
            if item.get("type", "event") == "event"
        ]

        def signature(item: dict[str, Any]) -> tuple[str, int, int, int]:
            return (
                str(item.get("title", "")).strip().casefold(),
                int(item.get("day_index", -1)),
                int(item.get("start_time_in_minutes", -1)),
                int(item.get("end_time_in_minutes", -1)),
            )

        known = {signature(item) for item in existing}
        accepted: list[dict[str, Any]] = []
        duplicates = 0
        for raw in events:
            item = raw.model_dump(exclude_none=True) if hasattr(raw, "model_dump") else dict(raw)
            item_signature = signature(item)
            if item_signature in known:
                duplicates += 1
                continue
            start = item_signature[2]
            end = item_signature[3]
            day = item_signature[1]
            for previous in [*existing, *accepted]:
                if previous.get("type", "event") != "event" or int(previous.get("day_index", -1)) != day:
                    continue
                prev_start = previous.get("start_time_in_minutes")
                prev_end = previous.get("end_time_in_minutes")
                if prev_start is None or prev_end is None:
                    continue
                if start < int(prev_end) and int(prev_start) < end:
                    raise ValueError(
                        f"Событие «{item.get('title', 'Без названия')}» пересекается с "
                        f"«{previous.get('title', 'Без названия')}» в выбранный день. Ничего не добавлено."
                    )
            known.add(item_signature)
            accepted.append(item)

        if not accepted:
            return {
                "success": True,
                "message": "Все указанные события уже есть в расписании; повторные записи не создавал.",
                "schedule_id": schedule_id,
                "events": [],
                "count": 0,
                "duplicates_skipped": duplicates,
            }
        created = database.add_events(schedule_id, accepted)
        count = len(created)
        return {
            "success": True,
            "message": f"Добавлено событий: {count}.",
            "schedule_id": schedule_id,
            "events": created,
            "count": count,
            "duplicates_skipped": duplicates,
        }

    def _replace_recurring_events(self, data: dict[str, Any]) -> dict[str, Any]:
        self._reject_unknown_fields(data, {"action", "schedule_id", "events", "replace_title", "replace_titles"})
        schedule_id = self._schedule_id(data)
        replace_title = str(data.get("replace_title") or "").strip()
        replace_titles = data.get("replace_titles")
        if replace_titles is not None and (
            not isinstance(replace_titles, list)
            or any(not isinstance(value, str) or not value.strip() for value in replace_titles)
        ):
            raise ValueError("Список названий для замены имеет неверный формат.")
        events = data.get("events")
        if not replace_title:
            raise ValueError("Не указано название повторяющейся серии.")
        if not isinstance(events, list) or not events:
            raise ValueError("Не переданы события для повторяющейся серии.")
        created, replaced_count = database.replace_recurring_events(
            schedule_id, replace_title, events, replace_titles=replace_titles
        )
        count = len(created)
        return {
            "success": True,
            "message": f"Обновлена серия «{replace_title}»: добавлено событий {count}, заменено старых {replaced_count}.",
            "schedule_id": schedule_id,
            "events": created,
            "count": count,
            "replaced_count": replaced_count,
        }

    def _create_items(self, data: dict[str, Any]) -> dict[str, Any]:
        self._reject_unknown_fields(data, {"action", "schedule_id", "events", "tasks"})
        schedule_id = self._schedule_id(data)
        events, tasks = data.get("events"), data.get("tasks")
        if not isinstance(events, list) or not events or not isinstance(tasks, list) or not tasks:
            raise ValueError("Нужны события и дедлайны.")
        for event in events:
            EventOperationArgs.model_validate(event)
        for task in tasks:
            if not isinstance(task, dict):
                raise ValueError("Некорректная задача.")
            self._reject_unknown_fields(task, self.TASK_FIELDS)
        created = database.add_events(schedule_id, events, tasks=tasks)
        return {"success": True, "message": "События и дедлайны добавлены.",
                "events": [i for i in created if i['type']=='event'],
                "tasks": [i for i in created if i['type']=='task'], "schedule_id": schedule_id}

    def _create_tasks(self, data: dict[str, Any]) -> dict[str, Any]:
        self._reject_unknown_fields(data, {"action", "schedule_id", "tasks"})
        schedule_id = self._schedule_id(data)
        tasks = data.get("tasks")
        if not isinstance(tasks, list) or not tasks:
            raise ValueError("Передайте список задач.")
        for task in tasks:
            if not isinstance(task, dict):
                raise ValueError("Некорректная задача.")
            self._reject_unknown_fields(task, self.TASK_FIELDS)
        created = database.add_tasks(schedule_id, tasks)
        return {"success": True, "message": "Дедлайны добавлены.", "tasks": created,
                "created_count": len(created), "schedule_id": schedule_id}

    def _create_task(self, data: dict[str, Any]) -> dict[str, Any]:
        self._reject_unknown_fields(data, {"action", "schedule_id", "id", *self.TASK_FIELDS})
        schedule_id = self._schedule_id(data)
        task_data = {
            field: data[field]
            for field in self.TASK_FIELDS
            if field in data
        }
        task_data.setdefault("priority", "medium")
        task_data.setdefault("status", "pending")
        task = database.create_task(schedule_id, task_data)
        message = f"Создал задачу «{task['title']}»."
        if task.get("deadline"):
            message += f" Срок — {task['deadline']}."
        else:
            message += " Дата выполнения пока не задана."
        return {
            "success": True,
            "message": message,
            "schedule_id": schedule_id,
            "task": {**task, "schedule_id": schedule_id},
        }

    def _update_task(self, data: dict[str, Any]) -> dict[str, Any]:
        self._reject_unknown_fields(
            data,
            {"action", "schedule_id", "id", "task_id", "item_id", *self.TASK_FIELDS},
        )
        schedule_id = self._schedule_id(data)
        task_id = self._element_id(data, allowed_keys=("task_id", "item_id"))
        changes = {
            field: data[field]
            for field in self.TASK_FIELDS
            if field in data
        }
        if not changes:
            raise ValueError("Не указаны поля для изменения задачи.")

        task = database.update_task(schedule_id, task_id, changes)
        return {
            "success": True,
            "message": "Задача обновлена.",
            "schedule_id": schedule_id,
            "task": {**task, "schedule_id": schedule_id},
        }

    def _update_event(self, data: dict[str, Any]) -> dict[str, Any]:
        self._reject_unknown_fields(
            data,
            {"action", "schedule_id", "event_id", "item_id", "title", "description",
             "day_index", "start_time_in_minutes", "end_time_in_minutes", "color"},
        )
        schedule_id = self._schedule_id(data)
        event_id = self._element_id(data, allowed_keys=("event_id", "item_id"))
        changes = {
            key: data[key]
            for key in ("title", "description", "day_index", "start_time_in_minutes", "end_time_in_minutes", "color")
            if key in data
        }
        if not changes:
            raise ValueError("Не указаны поля события для изменения.")
        current = next((item for item in database.get_events(schedule_id) if self._same_id(item.get("id"), event_id)), None)
        if current is None:
            raise ValueError(f"Событие с ID {event_id} не найдено.")
        if current.get("type", "event") != "event":
            raise ValueError("Указанный элемент не является событием.")
        updated = database.update_item(schedule_id, event_id, changes)
        return {
            "success": True,
            "message": "Событие обновлено.",
            "schedule_id": schedule_id,
            "event": updated,
        }

    def _update_events(self, data: dict[str, Any]) -> dict[str, Any]:
        self._reject_unknown_fields(
            data, {"action", "schedule_id", "event_ids", "color", "color_assignments"}
        )
        schedule_id = self._schedule_id(data)
        assignments = data.get("color_assignments")
        if assignments is not None:
            if data.get("event_ids") is not None or data.get("color") is not None:
                raise ValueError("Для разных цветов передавайте только color_assignments.")
            normalized_assignments = [
                item.model_dump() if isinstance(item, EventColorAssignment) else item
                for item in assignments
            ] if isinstance(assignments, list) else assignments
            updated = database.update_event_colors(schedule_id, normalized_assignments)
            distinct_count = len({str(item.get("color", "")).upper() for item in updated})
            if distinct_count != len(updated):
                raise ValueError("Назначенные цвета должны быть разными для каждого события.")
            return {
                "success": True,
                "message": f"Назначил {distinct_count} разных цветов {len(updated)} событиям.",
                "schedule_id": schedule_id,
                "events": updated,
                "updated_count": len(updated),
                "distinct_color_count": distinct_count,
            }

        event_ids = data.get("event_ids")
        color = data.get("color")
        if not isinstance(event_ids, list) or not event_ids:
            raise ValueError("Не выбраны события для перекрашивания.")
        if not isinstance(color, str) or not database._is_valid_color(color):
            raise ValueError("Выберите цвет из доступной палитры.")
        updated = database.update_events(schedule_id, event_ids, {"color": color})
        return {
            "success": True,
            "message": f"Изменил цвет у {len(updated)} событий.",
            "schedule_id": schedule_id,
            "events": updated,
            "updated_count": len(updated),
        }

    def _move_event(self, data: dict[str, Any]) -> dict[str, Any]:
        self._reject_unknown_fields(
            data,
            {"action", "schedule_id", "event_id", "item_id", "target_day_index",
             "start_time_in_minutes", "end_time_in_minutes"},
        )
        schedule_id = self._schedule_id(data)
        event_id = self._element_id(data, allowed_keys=("event_id", "item_id"))
        schedule = database.get_schedule(schedule_id)
        current = next((item for item in schedule.get("events", [])
                        if item.get("type", "event") == "event" and self._same_id(item.get("id"), event_id)), None)
        if current is None:
            raise ValueError(f"Событие с ID {event_id} не найдено.")

        old_day = int(current.get("day_index", 0))
        old_start = int(current.get("start_time_in_minutes", old_day * 1440))
        old_end = int(current.get("end_time_in_minutes", old_start + 60))
        duration = old_end - old_start
        target_day = data.get("target_day_index", old_day)
        if isinstance(target_day, bool):
            raise ValueError("День переноса должен быть целым числом от 0 до 27.")
        target_day = int(target_day)
        day_count = {"Day": 1, "Week": 7, "Month": 28}.get(schedule.get("period", "Week"), 7)
        if not 0 <= target_day < day_count:
            raise ValueError("Новый день находится за пределами выбранного расписания.")

        if data.get("start_time_in_minutes") is not None:
            new_start = int(data["start_time_in_minutes"])
            new_end = int(data.get("end_time_in_minutes", new_start + duration))
        else:
            day_shift = (target_day - old_day) * 1440
            new_start = old_start + day_shift
            new_end = old_end + day_shift
        if new_end <= new_start or new_end - new_start > 1440:
            raise ValueError("Новый временной интервал события некорректен.")
        if new_start // 1440 != target_day or (new_end - 1) // 1440 != target_day:
            raise ValueError("Новый интервал должен полностью находиться в выбранном дне.")

        updated = database.update_item(schedule_id, event_id, {
            "day_index": target_day,
            "start_time_in_minutes": new_start,
            "end_time_in_minutes": new_end,
        })
        return {
            "success": True,
            "message": "Событие перенесено.",
            "schedule_id": schedule_id,
            "event": updated,
            "before": {"day_index": old_day, "start_time_in_minutes": old_start, "end_time_in_minutes": old_end},
        }

    def _move_events(self, data: dict[str, Any]) -> dict[str, Any]:
        self._reject_unknown_fields(data, {"action", "schedule_id", "moves"})
        schedule_id = self._schedule_id(data)
        moves = data.get("moves")
        if not isinstance(moves, list) or not moves:
            raise ValueError("Для пакетного переноса укажите хотя бы одно событие.")

        day_changes: dict[int, int] = {}
        expected_state: dict[int, dict[str, Any]] = {}
        for move in moves:
            if not isinstance(move, dict):
                raise ValueError("Каждый перенос должен быть объектом.")
            allowed = {
                "event_id", "target_day_index", "expected_day_index",
                "expected_start_time_in_minutes", "expected_end_time_in_minutes",
            }
            if set(move) - allowed:
                raise ValueError("В переносе указаны неизвестные поля.")
            try:
                event_id = int(move["event_id"])
                target_day = int(move["target_day_index"])
                expected_day = int(move["expected_day_index"])
            except (KeyError, TypeError, ValueError, OverflowError) as exc:
                raise ValueError("У переноса отсутствует корректный ID или день.") from exc
            if event_id <= 0 or event_id in day_changes:
                raise ValueError("ID события должен быть положительным и не повторяться.")
            if not 0 <= target_day <= 27 or not 0 <= expected_day <= 27:
                raise ValueError("Индекс дня находится вне допустимого диапазона.")
            expected_start = move.get("expected_start_time_in_minutes")
            expected_end = move.get("expected_end_time_in_minutes")
            if expected_start is not None:
                expected_start = int(expected_start)
            if expected_end is not None:
                expected_end = int(expected_end)
            day_changes[event_id] = target_day
            expected_state[event_id] = {
                "day_index": expected_day,
                "start_time_in_minutes": expected_start,
                "end_time_in_minutes": expected_end,
            }

        updated = database.move_events_by_id(
            schedule_id, day_changes, expected_state=expected_state
        )
        return {
            "success": True,
            "message": f"Перенесено событий: {len(updated)}.",
            "schedule_id": schedule_id,
            "events": updated,
            "moved_count": len(updated),
        }

    def _delete_event(self, data: dict[str, Any]) -> dict[str, Any]:
        self._reject_unknown_fields(data, {"action", "schedule_id", "event_id", "item_id"})
        schedule_id = self._schedule_id(data)
        event_id = self._element_id(data, allowed_keys=("event_id", "item_id"))
        database.delete_event_by_id(schedule_id, event_id)
        return {"success": True, "message": "Событие удалено.", "schedule_id": schedule_id, "event_id": event_id}

    def _delete_all_events(self, data: dict[str, Any]) -> dict[str, Any]:
        schedule_id = self._schedule_id(data, required=True)
        deleted_count = database.delete_all_events(schedule_id)
        return {
            "success": True,
            "action": "delete_all_events",
            "schedule_id": schedule_id,
            "deleted_count": deleted_count,
            "message": f"Удалено событий: {deleted_count}.",
        }

    def _delete_task(self, data: dict[str, Any]) -> dict[str, Any]:
        self._reject_unknown_fields(
            data, {"action", "schedule_id", "id", "task_id", "item_id"}
        )
        schedule_id = self._schedule_id(data)
        task_id = self._element_id(data, allowed_keys=("task_id", "item_id"))
        database.delete_task(schedule_id, task_id)
        return {
            "success": True,
            "message": "Задача удалена.",
            "schedule_id": schedule_id,
            "task_id": task_id,
        }


    @staticmethod
    def _schedule_id(data: dict[str, Any], *, required: bool = True) -> int | None:
        value = data.get("schedule_id")
        if value is None:
            value = data.get("id")
        if value is None:
            if required:
                raise ValueError("Не указан schedule_id — выберите расписание.")
            return None
        if isinstance(value, bool):
            raise ValueError("schedule_id должен быть целым числом.")
        if isinstance(value, float) and not value.is_integer():
            raise ValueError("schedule_id должен быть целым числом.")
        try:
            result = int(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("schedule_id должен быть целым числом.") from exc
        if result <= 0:
            raise ValueError("schedule_id должен быть положительным числом.")
        return result

    @staticmethod
    def _has_element_id(data: dict[str, Any]) -> bool:
        return any(data.get(key) is not None for key in ("item_id", "task_id", "event_id"))

    @staticmethod
    def _explicit_element_type(data: dict[str, Any]) -> str | None:
        has_task_id = data.get("task_id") is not None
        has_event_id = data.get("event_id") is not None
        if has_task_id and has_event_id:
            raise ValueError("Укажите только одно поле: task_id или event_id.")
        if has_task_id:
            return "task"
        if has_event_id:
            return "event"
        return None

    @staticmethod
    def _element_id(
        data: dict[str, Any],
        *,
        allowed_keys: tuple[str, ...] = ("item_id", "task_id", "event_id"),
    ) -> int:
        supplied = [key for key in allowed_keys if data.get(key) is not None]
        if not supplied:
            expected = " или ".join(allowed_keys)
            raise ValueError(f"Не указан ID элемента ({expected}).")
        if len(supplied) > 1:
            raise ValueError(
                "Укажите только одно поле ID: " + ", ".join(supplied) + "."
            )
        value = data[supplied[0]]
        if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
            raise ValueError("ID элемента должен быть целым числом.")
        try:
            result = int(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("ID элемента должен быть целым числом.") from exc
        if result <= 0:
            raise ValueError("ID элемента должен быть положительным числом.")
        return result

    @staticmethod
    def _same_id(left: Any, right: int) -> bool:
        try:
            return int(left) == right
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _reject_unknown_fields(data: dict[str, Any], allowed: set[str]) -> None:
        unknown = sorted(set(data) - allowed)
        if unknown:
            raise ValueError(
                "Неизвестные поля запроса: " + ", ".join(unknown) + "."
            )

    @staticmethod
    def _error(message: str) -> dict[str, Any]:
        return {"success": False, "message": message}
