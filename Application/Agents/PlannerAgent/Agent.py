from __future__ import annotations

import json
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from Application.Agents.common.runtime import AgentRuntimeError, create_agent_llm, run_tool_once
from Application.Agents.common.contracts import make_agent_task
from Application.Agents.common.temporal import is_deadline_marker
from Application.Agents.common.observability import trace_event
from Application.Agents.PlannerAgent.prompts import SYSTEM_PROMPT
from Application.Database import database


class PlannerOperationArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Literal["plan_day", "check_load", "rebalance_schedule", "find_free_slots", "plan_events"] = Field(description="Намерение, уже определённое OrchestratorAgent.")




class RebalanceScheduleArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_events_per_day: int = Field(default=1, ge=1, le=7)
    strategy: Literal["balanced", "fewest_moves", "spread_apart"] = "balanced"
    scope_color: str | None = None

class PlannerAgent:
    """Анализирует расписание через LLM и проверяемый Python-алгоритм.

    Агент получает снимок расписания, предлагает интервалы и не меняет базу.
    Результат проверяет ConflictAgent; сохранение выполняется отдельно.
    """

    WORKDAY_START = 9 * 60
    WORKDAY_END = 22 * 60
    PERIOD_DAYS = {"Day": 1, "Week": 7, "Month": 28}
    PRIORITY_ORDER = {"high": 0, "medium": 1, "low": 2}

    def __init__(self, theme_id_file: str | None = None, *, enable_llm: bool = True) -> None:
        self.theme_id_file = theme_id_file
        self.enable_llm = enable_llm
        self._llm = None

    def choose_event_window(self, items, event_id, day, duration, lower, upper):
        """Find a legal slot without treating a window as event duration."""
        result=self._find_free_slots({"duration":duration,"start":lower,"end":upper,"days":[day],"count":1},
                                     [x for x in items if x.get("id") != event_id],7)
        if result.get("status") != "ok":
            raise ValueError("Нет свободного окна указанной длительности. Ничего не изменено.")
        return result["slots"][0]

    def run_with_llm(self, data: dict[str, Any], command: str = "") -> dict[str, Any]:
        trace_event(
            "agent.input_received", agent="PlannerAgent", command=command,
            payload=data,
        )
        if not self.enable_llm:
            return self.run(data)

        try:
            from langchain_core.tools import StructuredTool

            def execute_planning_operation(intent: str) -> dict[str, Any]:
                if intent != data.get("intent"):
                    raise ValueError("PlannerAgent получил другое намерение, чем передал оркестратор.")
                return self.run(data)

            tool = StructuredTool.from_function(
                func=execute_planning_operation,
                name="execute_planning_operation",
                description="Запустить проверяемый алгоритм планирования или анализа загрузки для выбранного расписания.",
                args_schema=PlannerOperationArgs,
            )
            context = make_agent_task(
                instruction="Построй план или проанализируй загрузку расписания с помощью execute_planning_operation.",
                user_request=command,
                context={
                    "intent": data.get("intent"),
                    "slot_request": data.get("slot_request", {}),
                    "schedule": data.get("schedule", {}),
                    "tasks": data.get("tasks", []),
                    "events": data.get("events", []),
                    "memory_context": data.get("memory_context", {}),
                    "schedule_version_context": data.get("schedule_version_context", {}),
                },
                constraints=[
                    "Не записывай изменения в хранилище.",
                    "Не меняй ограничения, ID, длительности и уже заданные временные рамки.",
                    "Возвращай только результат, основанный на переданном снимке расписания.",
                ],
                expected_output="План-кандидат или анализ загрузки; запись выполняют другие компоненты.",
            )
            result = run_tool_once(
                llm=self._get_llm(),
                tool=tool,
                system_prompt=SYSTEM_PROMPT,
                user_content=json.dumps(context, ensure_ascii=False),
                args_schema=PlannerOperationArgs,
                agent_name="planner",
            )
            if not isinstance(result, dict):
                raise AgentRuntimeError("PlannerAgent вернул неожиданный тип результата.")
            return {**result, "llm_used": True}
        except Exception as exc:
            import traceback
            trace_event(
                "agent.llm_fallback", agent="PlannerAgent", intent=data.get("intent"),
                schedule_id=data.get("schedule_id"), error_type=type(exc).__name__,
                error=str(exc), traceback=traceback.format_exc(), fallback="deterministic",
            )
            result = self.run(data)
            print(f"[{self.__class__.__name__}] LLM fallback: {type(exc).__name__}: {exc}")
            return {**result, "llm_used": False, "fallback": "deterministic", "agent_error": type(exc).__name__}

    def _get_llm(self):
        if self._llm is None:
            self._llm = create_agent_llm("planner")
        return self._llm


    def run(self, data: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(data, dict):
            return self._error("PlannerAgent ожидает объект с расписанием.")

        schedule = data.get("schedule") or {}
        if not isinstance(schedule, dict):
            return self._error("Параметры расписания должны быть объектом.")

        period = schedule.get("period", "Week")
        day_count = self.PERIOD_DAYS.get(period)
        if day_count is None:
            return self._error(f"Неизвестный период расписания: {period}.")

        workday_start = self._minute(data.get("workday_start_minutes", self.WORKDAY_START))
        workday_end = self._minute(data.get("workday_end_minutes", self.WORKDAY_END))
        if workday_start is None or workday_end is None or workday_end <= workday_start:
            return self._error("Рабочее окно должно содержать корректные минуты начала и окончания.")
        if workday_start >= 1440 or workday_end > 1440:
            return self._error("Рабочее окно должно находиться в пределах одного дня.")

        extracted = self._extract_items(data)
        if isinstance(extracted, dict) and extracted.get("status") == "error":
            return extracted
        tasks, events = extracted  # type: ignore[misc]

        today = self._parse_today(data.get("today"))
        current_day = self._current_day_index(period, today)
        current_time = self._minute(data.get("current_time_minutes", workday_start))
        if current_time is None or current_time > 1439:
            return self._error("Текущее время должно находиться в пределах 00:00–23:59.")

        if data.get("intent") == "find_free_slots":
            return self._find_free_slots(data.get("slot_request") or {}, [*events, *tasks], day_count)

        if data.get("intent") == "check_load":
            return self._check_load(events, tasks, day_count, workday_start, workday_end)

        if data.get("intent") == "rebalance_schedule":
            return self.plan_balanced_load({"schedule": schedule, "events": events})

        if data.get("intent") == "plan_events":
            return self._plan_events(
                schedule=schedule,
                events=events,
                tasks=tasks,
                request=data.get("event_request") or {},
                day_count=day_count,
                today=today,
                current_time=current_time,
            )

        return self._plan(
            tasks=tasks,
            events=events,
            period=period,
            day_count=day_count,
            current_day=current_day,
            current_time=current_time,
            today=today,
            workday_start=workday_start,
            workday_end=workday_end,
        )


    def _extract_items(
        self, data: dict[str, Any]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | dict[str, Any]:
        """Извлекает tasks и events из входных данных.

        Поддерживает два формата:
        - раздельные списки events/tasks: имя списка — источник истины,
          поле type проставляется принудительно;
        - общий список items: источник истины — поле type (fallback: event).

        Если в events встретился элемент с type="task" или в tasks — с
        type="event", возвращается ошибка: списки перепутаны.

        Возвращает (tasks, events) либо словарь ошибки (status="error").
        """
        items = data.get("items")

        if items is None:
            raw_events = data.get("events")
            raw_tasks = data.get("tasks")
            if raw_events is None:
                raw_events = []
            if raw_tasks is None:
                raw_tasks = []

            if not isinstance(raw_events, list) or not isinstance(raw_tasks, list):
                return self._error("Списки событий и дедлайнов должны быть списками.")

            for item in raw_events:
                if not isinstance(item, dict):
                    return self._error(
                        "Список событий повреждён: элементы должны быть объектами."
                    )
            for item in raw_tasks:
                if not isinstance(item, dict):
                    return self._error(
                        "Список дедлайнов повреждён: элементы должны быть объектами."
                    )

            misplaced_in_events = [
                item for item in raw_events if item.get("type") == "task"
            ]
            if misplaced_in_events:
                ids = ", ".join(
                    str(item.get("id", "?")) for item in misplaced_in_events
                )
                return self._error(
                    "В списке events найдены элементы с type='task' "
                    f"(id: {ids}). Проверьте, не перепутаны ли events и tasks."
                )

            misplaced_in_tasks = [
                item for item in raw_tasks if item.get("type") == "event"
            ]
            if misplaced_in_tasks:
                ids = ", ".join(
                    str(item.get("id", "?")) for item in misplaced_in_tasks
                )
                return self._error(
                    "В списке tasks найдены элементы с type='event' "
                    f"(id: {ids}). Проверьте, не перепутаны ли events и tasks."
                )

            events = [{**item, "type": "event"} for item in raw_events]
            tasks = [{**item, "type": "task"} for item in raw_tasks]
            return tasks, events

        if not isinstance(items, list):
            return self._error(
                "Список элементов расписания повреждён: ожидается список."
            )
        for item in items:
            if not isinstance(item, dict):
                return self._error(
                    "Список элементов расписания повреждён: элементы должны быть объектами."
                )

        tasks = [item for item in items if item.get("type") == "task"]
        events = [item for item in items if item.get("type", "event") == "event"]
        return tasks, events


    def _plan(
        self,
        *,
        tasks: list[dict[str, Any]],
        events: list[dict[str, Any]],
        period: str,
        day_count: int,
        current_day: int,
        current_time: int,
        today: date,
        workday_start: int,
        workday_end: int,
    ) -> dict[str, Any]:
        occupied: dict[int, list[tuple[int, int, str, int | None]]] = {
            day: [] for day in range(day_count)
        }

        invalid_events: list[dict[str, Any]] = []
        unsafe_existing_intervals = False
        for event in events:
            raw_start = event.get("start_time_in_minutes")
            raw_end = event.get("end_time_in_minutes")
            if raw_start is not None or raw_end is not None:
                if not self._reserve_item(occupied, event):
                    invalid_events.append(self._brief(
                        event, "У события некорректный или неполный временной интервал."
                    ))
                    unsafe_existing_intervals = True

        pending: list[tuple[int, int, int, dict[str, Any]]] = []
        already_scheduled: list[dict[str, Any]] = []
        needs_duration: list[dict[str, Any]] = []
        overdue: list[dict[str, Any]] = []
        invalid_tasks: list[dict[str, Any]] = []

        for task in tasks:
            if task.get("status") == "completed":
                if self._has_complete_interval(task):
                    if not self._reserve_item(occupied, task):
                        invalid_tasks.append(self._brief(
                            task, "У завершённого дедлайна некорректный временной интервал."
                        ))
                        unsafe_existing_intervals = True
                elif not is_deadline_marker(task) and (task.get("start_time_in_minutes") is not None
                      or task.get("end_time_in_minutes") is not None):
                    invalid_tasks.append(self._brief(
                        task, "У завершённого дедлайна сохранён некорректный или неполный интервал."
                    ))
                    unsafe_existing_intervals = True
                continue

            if self._has_complete_interval(task):
                if self._reserve_item(occupied, task):
                    already_scheduled.append(task)
                else:
                    invalid_tasks.append(self._brief(
                        task, "У существующего интервала некорректное время."
                    ))
                    unsafe_existing_intervals = True
                continue

            raw_start = task.get("start_time_in_minutes")
            raw_end = task.get("end_time_in_minutes")
            if not is_deadline_marker(task) and (raw_start is not None or raw_end is not None):
                if raw_start is None or raw_end is None:
                    reason = "У дедлайна задана только одна граница времени. Укажите полный интервал."
                else:
                    reason = "У дедлайна некорректный временной интервал."
                invalid_tasks.append(self._brief(task, reason))
                unsafe_existing_intervals = True
                continue

            if is_deadline_marker(task) and (raw_start is not None or raw_end is not None):
                needs_duration.append(self._brief(task, "Дедлайн с точным временем; рабочий интервал задаётся отдельно."))
                continue
            duration = self._positive_int(task.get("estimated_duration_minutes"))
            if duration is None:
                needs_duration.append(self._brief(task, "Не указана длительность."))
                continue
            if duration > workday_end - workday_start:
                invalid_tasks.append(self._brief(
                    task,
                    f"Длительность больше рабочего окна ({(workday_end - workday_start) // 60} ч).",
                ))
                continue

            task_id = self._positive_int(task.get("id"))
            if task_id is None:
                invalid_tasks.append(self._brief(task, "У дедлайна отсутствует корректный ID."))
                continue

            due_day, is_overdue, due_reason = self._deadline_day(
                task, period, day_count, today, current_day
            )
            if is_overdue:
                overdue.append(self._brief(task, due_reason or "Дедлайн уже прошёл."))
                continue
            if due_reason:
                invalid_tasks.append(self._brief(task, due_reason))
                continue
            if due_day < current_day:
                invalid_tasks.append(self._brief(task, "Указанный день расписания уже прошёл."))
                continue

            priority = self.PRIORITY_ORDER.get(str(task.get("priority", "medium")), 1)
            pending.append((due_day, priority, task_id, task))

        pending.sort(key=lambda row: (row[0], row[1], row[2], str(row[3].get("title", "")).lower()))

        assignments: list[dict[str, Any]] = []
        unscheduled: list[dict[str, Any]] = []

        for due_day, _priority, task_id, task in pending:
            if unsafe_existing_intervals:
                unscheduled.append(self._brief(
                    task,
                    "Сначала исправьте неполные или некорректные интервалы существующих записей."
                ))
                continue
            duration = int(task["estimated_duration_minutes"])
            placement = self._find_slot(
                occupied=occupied,
                start_day=current_day,
                end_day=due_day,
                duration=duration,
                workday_start=workday_start,
                workday_end=workday_end,
                current_time=current_time,
            )
            if placement is None:
                unscheduled.append(self._brief(
                    task,
                    "До дедлайна не осталось подходящего непрерывного свободного окна.",
                ))
                continue

            day_index, start, end = placement
            assignment = {
                "task_id": task_id,
                "title": str(task.get("title", "Без названия")),
                "day_index": day_index,
                "start_time_in_minutes": start,
                "end_time_in_minutes": end,
                "estimated_duration_minutes": duration,
                "deadline": task.get("deadline"),
            }
            assignments.append(assignment)
            occupied[day_index].append((start, end, assignment["title"], task_id))
            occupied[day_index].sort(key=lambda value: (value[0], value[1]))

        unresolved = needs_duration or overdue or unscheduled or invalid_tasks or invalid_events
        if assignments and not unresolved:
            status = "complete"
        elif assignments:
            status = "partial"
        elif unresolved:
            status = "needs_input"
        else:
            status = "nothing_to_plan"

        return {
            "agent": "PlannerAgent",
            "status": status,
            "assignments": assignments,
            "already_scheduled": [self._brief(item) for item in already_scheduled],
            "needs_duration": needs_duration,
            "overdue": overdue,
            "unscheduled": unscheduled,
            "invalid_tasks": invalid_tasks,
            "invalid_events": invalid_events,
            "workday": {"start_minutes": workday_start, "end_minutes": workday_end},
            "current_day_index": current_day,
            "current_time_minutes": current_time,
            "day_count": day_count,
            "message": self._summary_text(
                assignments, needs_duration, overdue, unscheduled,
                already_scheduled, invalid_tasks, invalid_events,
            ),
        }


    def _plan_events(
        self,
        *,
        schedule: dict[str, Any],
        events: list[dict[str, Any]],
        tasks: list[dict[str, Any]],
        request: dict[str, Any],
        day_count: int,
        today: date,
        current_time: int,
    ) -> dict[str, Any]:
        """Распределяет новые повторяющиеся события по периоду расписания.

        Для недельного и месячного расписания используются все дни периода:
        это шаблон расписания, а не ограничение только оставшимися днями недели.
        Для расписания одного дня учитывается текущее время.

        distribution="first_available" трактуется буквально: сначала размещаем
        события в самых ранних днях, где реально есть свободное окно рядом с
        preferred_time; в ответе day_indices содержит только использованные дни.
        """
        if not isinstance(request, dict):
            return self._error("Параметры новых событий должны быть объектом.")

        title = str(request.get("title") or "").strip()
        count = self._positive_int(request.get("event_count"))
        preferred_time = self._minute(request.get("preferred_time_minutes"))
        duration = self._positive_int(request.get("estimated_duration_minutes"))
        distribution = request.get("distribution") or "evenly"
        if not title:
            return self._error("Не указано название нового события.")
        if count is None or count > day_count:
            return self._error(f"Количество событий должно быть от 1 до {day_count} для этого периода.")
        if preferred_time is None or preferred_time > 1439:
            return self._error("Укажите время начала события в пределах 00:00–23:59.")
        if duration is None or duration > 1440:
            return self._error("Укажите длительность события от 1 до 1440 минут.")
        if preferred_time + duration > 1440:
            return self._error("Событие выходит за пределы суток. Выберите более раннее время или меньшую длительность.")
        if distribution not in {"evenly", "custom", "first_available"}:
            distribution = "evenly"

        requested_days = request.get("day_indices")
        if distribution == "custom":
            if not isinstance(requested_days, list) or len(requested_days) != count:
                return self._error("Для собственного распределения укажите день для каждого события.")
            day_indices: list[int] = []
            for raw_day in requested_days:
                day = self._nonnegative_int(raw_day)
                if day is None or day >= day_count:
                    return self._error("Один из выбранных дней находится за пределами расписания.")
                if day in day_indices:
                    return self._error("Для собственного распределения выбраны повторяющиеся дни.")
                day_indices.append(day)
        elif distribution == "first_available":
            day_indices = list(range(day_count))
        else:
            day_indices = [int(index * day_count / count) for index in range(count)]

        occupied: dict[int, list[tuple[int, int, str, int | None]]] = {
            day: [] for day in range(day_count)
        }
        invalid_existing: list[dict[str, Any]] = []
        for item in [*events, *tasks]:
            if is_deadline_marker(item):
                continue
            raw_start = item.get("start_time_in_minutes")
            raw_end = item.get("end_time_in_minutes")
            if raw_start is None and raw_end is None:
                continue
            if not self._reserve_item(occupied, item):
                invalid_existing.append(self._brief(
                    item, "Существующий интервал неполный или некорректный."
                ))

        if invalid_existing:
            return {
                "agent": "PlannerAgent",
                "status": "needs_input",
                "assignments": [],
                "event_creations": [],
                "requested_count": count,
                "created_count": 0,
                "unscheduled_events": [],
                "invalid_existing": invalid_existing,
                "message": "Сначала исправьте неполные или некорректные интервалы существующих записей.",
            }

        color = request.get("color") or "#8AF3D1"
        description = str(request.get("description") or "").strip()
        creations: list[dict[str, Any]] = []
        unscheduled: list[dict[str, Any]] = []
        chosen_days: list[int] = []

        for index, day_index in enumerate(day_indices):
            if distribution == "first_available" and len(creations) >= count:
                break

            day_offset = day_index * 1440
            candidates = [preferred_time]
            for delta in range(15, 91, 15):
                candidates.extend((preferred_time + delta, preferred_time - delta))

            placed: tuple[int, int] | None = None
            for local_start in candidates:
                local_end = local_start + duration
                if local_start < 0 or local_end > 1440:
                    continue
                if schedule.get("period") == "Day" and local_start < current_time:
                    continue
                absolute_start = day_offset + local_start
                absolute_end = day_offset + local_end
                collision = any(
                    absolute_start < busy_end and busy_start < absolute_end
                    for busy_start, busy_end, _name, _item_id in occupied[day_index]
                )
                if not collision:
                    placed = (absolute_start, absolute_end)
                    break

            if placed is None:
                if distribution != "first_available":
                    unscheduled.append({
                        "title": title,
                        "day_index": day_index,
                        "reason": "В выбранный день нет свободного окна рядом с указанным временем.",
                    })
                continue

            start, end = placed
            creation = {
                "title": title,
                "description": description,
                "day_index": day_index,
                "start_time_in_minutes": start,
                "end_time_in_minutes": end,
                "duration_minutes": duration,
                "color": color,
                "occurrence": len(creations) + 1,
            }
            creations.append(creation)
            chosen_days.append(day_index)
            occupied[day_index].append((start, end, title, None))

        if distribution == "first_available" and len(creations) < count:
            unscheduled.append({
                "title": title,
                "reason": "В оставшихся днях периода не найдено достаточно свободных окон.",
                "missing_count": count - len(creations),
            })

        if len(creations) == count:
            status = "complete"
            message = f"Подготовил {count} событий «{title}» с интервалом {duration // 60} ч {duration % 60:02d} мин."
        elif creations:
            status = "partial"
            message = f"Удалось подобрать время для {len(creations)} из {count} событий «{title}»."
        else:
            status = "needs_input"
            message = f"Не удалось разместить события «{title}» рядом с {preferred_time // 60:02d}:{preferred_time % 60:02d}."

        return {
            "agent": "PlannerAgent",
            "status": status,
            "assignments": [],
            "event_creations": creations,
            "requested_count": count,
            "created_count": len(creations),
            "unscheduled_events": unscheduled,
            "day_indices": chosen_days if distribution == "first_available" else day_indices,
            "preferred_time_minutes": preferred_time,
            "duration_minutes": duration,
            "message": message,
        }


    def _check_load(
        self,
        events: list[dict[str, Any]],
        tasks: list[dict[str, Any]],
        day_count: int,
        workday_start: int,
        workday_end: int,
    ) -> dict[str, Any]:
        """Считает загрузку по дням. Битые интервалы не теряются, а возвращаются
        в invalid_items: иначе пользователь видел бы заниженную нагрузку без
        предупреждения.
        """
        occupied: dict[int, list[tuple[int, int, str, int | None]]] = {
            day: [] for day in range(day_count)
        }
        invalid_items: list[dict[str, Any]] = []
        for item in [*events, *tasks]:
            if is_deadline_marker(item):
                continue
            raw_start = item.get("start_time_in_minutes")
            raw_end = item.get("end_time_in_minutes")
            if raw_start is None and raw_end is None:
                continue
            if not self._reserve_item(occupied, item):
                invalid_items.append(self._brief(
                    item, "Интервал неполный или некорректный."
                ))

        available = workday_end - workday_start
        rows: list[dict[str, Any]] = []
        for day in range(day_count):
            intervals = sorted(occupied[day], key=lambda row: (row[0], row[1]))
            clipped: list[tuple[int, int]] = []
            for start, end, _title, _item_id in intervals:
                local_start = max(workday_start, start - day * 1440)
                local_end = min(workday_end, end - day * 1440)
                if local_end > local_start:
                    clipped.append((local_start, local_end))
            busy = self._union_minutes(clipped)
            rows.append({
                "day_index": day,
                "busy_minutes": busy,
                "free_minutes": max(0, available - busy),
                "load_percent": round(min(100, busy / available * 100), 1),
                "items": [
                    {"title": title, "start": start, "end": end}
                    for start, end, title, _item_id in intervals
                ],
            })

        return {
            "agent": "PlannerAgent",
            "status": "analysis" if not invalid_items else "partial",
            "assignments": [],
            "load": rows,
            "invalid_items": invalid_items,
            "workday": {"start_minutes": workday_start, "end_minutes": workday_end},
        }


    def _find_free_slots(self, request, items, day_count):
        """Find one nonoverlapping interval per requested day, without mutation."""
        duration = self._positive_int(request.get("duration"))
        lower = self._minute(request.get("start"))
        upper = self._minute(request.get("end"))
        days = request.get("days")
        count = self._positive_int(request.get("count", 1))
        if (duration is None or lower is None or upper is None or count is None
                or not 0 <= lower < upper <= 1440 or not isinstance(days, list)
                or any(not isinstance(d,int) or not 0 <= d < day_count for d in days)):
            return self._error("Некорректные параметры поиска свободного времени.")
        occupied = {d: [] for d in range(day_count)}
        for item in items:
            if is_deadline_marker(item) or (item.get("start_time_in_minutes") is None and item.get("end_time_in_minutes") is None):
                continue
            if not self._reserve_item(occupied, item):
                return self._error("Некорректный занятый интервал: " + str(item.get("title", "")))
        slots = []
        for day in days:
            bound = upper
            day_lower = max(lower, int((request.get("lower_by_day") or {}).get(str(day), lower)))
            if request.get("before_title"):
                starts = [a-day*1440 for a,b,title,_ in occupied[day]
                          if request["before_title"].casefold() in title.casefold()]
                if starts:
                    bound = min(bound, min(starts))
            slot = self._find_slot(occupied=occupied,start_day=day,end_day=day,duration=duration,
                                   workday_start=day_lower,workday_end=bound)
            if slot is not None:
                d,a,b=slot
                slots.append({"day_index":d,"start_time_in_minutes":a,"end_time_in_minutes":b})
                if len(slots) == count:
                    break
        return {"agent":"PlannerAgent", "status":"ok" if len(slots)==count else "needs_input",
                "slots":slots, "requested_count":count}

    @staticmethod
    def _find_slot(
        *,
        occupied: dict[int, list[tuple[int, int, str, int | None]]],
        start_day: int,
        end_day: int,
        duration: int,
        workday_start: int,
        workday_end: int,
        current_time: int | None = None,
    ) -> tuple[int, int, int] | None:
        if duration <= 0 or duration > workday_end - workday_start:
            return None

        for day_index in range(start_day, end_day + 1):
            intervals = sorted(occupied[day_index], key=lambda row: (row[0], row[1]))
            candidate = workday_start
            if day_index == start_day and current_time is not None:
                candidate = max(candidate, current_time)
            day_offset = day_index * 1440
            for busy_start, busy_end, _busy_title, _busy_id in intervals:
                busy_start_local = busy_start - day_offset
                busy_end_local = busy_end - day_offset
                if busy_end_local <= candidate:
                    continue
                if candidate + duration <= min(busy_start_local, workday_end):
                    start = day_offset + candidate
                    return day_index, start, start + duration
                candidate = max(candidate, busy_end_local)
                if candidate + duration > workday_end:
                    break
            if candidate + duration <= workday_end:
                start = day_offset + candidate
                return day_index, start, start + duration
        return None

    @staticmethod
    def _reserve_item(
        occupied: dict[int, list[tuple[int, int, str, int | None]]],
        item: dict[str, Any],
    ) -> bool:
        start = PlannerAgent._nonnegative_int(item.get("start_time_in_minutes"))
        end = PlannerAgent._nonnegative_int(item.get("end_time_in_minutes"))
        if start is None or end is None or end <= start:
            return False
        day_index = start // 1440
        if day_index not in occupied or (end - 1) // 1440 != day_index:
            return False
        occupied[day_index].append((
            start, end, str(item.get("title", "Без названия")),
            PlannerAgent._positive_int(item.get("id")),
        ))
        return True

    @staticmethod
    def _has_complete_interval(item: dict[str, Any]) -> bool:
        start = PlannerAgent._nonnegative_int(item.get("start_time_in_minutes"))
        end = PlannerAgent._nonnegative_int(item.get("end_time_in_minutes"))
        return (
            start is not None and end is not None and end > start
            and start // 1440 == (end - 1) // 1440
        )

    @staticmethod
    def _deadline_day(
        task: dict[str, Any],
        period: str,
        day_count: int,
        today: date,
        current_day: int,
    ) -> tuple[int, bool, str | None]:
        raw_deadline = task.get("deadline")
        deadline = None
        if raw_deadline not in (None, ""):
            try:
                deadline = date.fromisoformat(str(raw_deadline))
            except (TypeError, ValueError):
                return day_count - 1, False, "Дата дедлайна задана некорректно."
            if deadline.isoformat() != str(raw_deadline):
                return day_count - 1, False, "Дата дедлайна должна быть в формате YYYY-MM-DD."
            if deadline < today:
                return 0, True, "Дедлайн уже прошёл."

        if task.get("day_index") is not None:
            explicit = PlannerAgent._nonnegative_int(task.get("day_index"))
            if explicit is None:
                return day_count - 1, False, "Индекс дня дедлайна задан некорректно."
            if explicit >= day_count:
                return day_count - 1, False, "Указанный день находится за пределами расписания."
            return explicit, False, None

        if deadline is None:
            return day_count - 1, False, None
        if period == "Day":
            return 0, False, None
        if period == "Week":
            due_day = deadline.weekday()
            if deadline > today and (deadline - today).days >= 7 - today.weekday():
                return day_count - 1, False, None
            if due_day < current_day and deadline >= today:
                return day_count - 1, False, None
            return due_day, False, None

        if (deadline.year, deadline.month) != (today.year, today.month):
            return day_count - 1, False, None
        return min(deadline.day - 1, day_count - 1), False, None

    @staticmethod
    def _parse_today(value: Any) -> date:
        if isinstance(value, date) and not isinstance(value, datetime):
            return value
        if isinstance(value, str):
            try:
                return date.fromisoformat(value[:10])
            except ValueError:
                pass
        return datetime.now().astimezone().date()

    @staticmethod
    def _current_day_index(period: str, today: date) -> int:
        if period == "Day":
            return 0
        if period == "Week":
            return today.weekday()
        return min(today.day - 1, 27)


    @staticmethod
    def _parse_int(
        value: Any,
        *,
        min_value: int | None = None,
        max_value: int | None = None,
    ) -> int | None:
        """Приводит значение к int с проверкой границ.

        Отсекает bool, None, дробные float и значения вне [min_value, max_value].
        """
        if isinstance(value, bool) or value is None:
            return None
        if isinstance(value, float) and not value.is_integer():
            return None
        try:
            number = int(value)
        except (TypeError, ValueError, OverflowError):
            return None
        if min_value is not None and number < min_value:
            return None
        if max_value is not None and number > max_value:
            return None
        return number

    @classmethod
    def _minute(cls, value: Any) -> int | None:
        """Неотрицательное число минут (>= 0)."""
        return cls._parse_int(value, min_value=0)

    @classmethod
    def _positive_int(cls, value: Any) -> int | None:
        """Строго положительное число (> 0)."""
        return cls._parse_int(value, min_value=1)

    @classmethod
    def _nonnegative_int(cls, value: Any) -> int | None:
        """Неотрицательное число (>= 0). Синоним _minute для идентификаторов/индексов."""
        return cls._parse_int(value, min_value=0)

    @staticmethod
    def _union_minutes(intervals: list[tuple[int, int]]) -> int:
        if not intervals:
            return 0
        intervals = sorted(intervals)
        total = 0
        start, end = intervals[0]
        for next_start, next_end in intervals[1:]:
            if next_start <= end:
                end = max(end, next_end)
            else:
                total += end - start
                start, end = next_start, next_end
        return total + end - start

    @staticmethod
    def _brief(task: dict[str, Any], reason: str | None = None) -> dict[str, Any]:
        result = {
            "task_id": task.get("id"),
            "title": task.get("title", "Без названия"),
            "deadline": task.get("deadline"),
            "estimated_duration_minutes": task.get("estimated_duration_minutes"),
        }
        if reason:
            result["reason"] = reason
        return result

    @staticmethod
    def _summary_text(
        assignments: list[dict[str, Any]],
        needs_duration: list[dict[str, Any]],
        overdue: list[dict[str, Any]],
        unscheduled: list[dict[str, Any]],
        already_scheduled: list[dict[str, Any]],
        invalid_tasks: list[dict[str, Any]],
        invalid_events: list[dict[str, Any]],
    ) -> str:
        if not any((
            assignments, needs_duration, overdue, unscheduled,
            already_scheduled, invalid_tasks, invalid_events,
        )):
            return "В расписании нет дедлайнов, которым нужно назначить время."
        parts = [f"Распределено дедлайнов: {len(assignments)}."]
        if needs_duration:
            parts.append(f"Без длительности: {len(needs_duration)}.")
        if overdue:
            parts.append(f"С прошедшим сроком: {len(overdue)}.")
        if unscheduled:
            parts.append(f"Не удалось разместить: {len(unscheduled)}.")
        if invalid_tasks:
            parts.append(f"Некорректных дедлайнов: {len(invalid_tasks)}.")
        if invalid_events:
            parts.append(f"Некорректных событий: {len(invalid_events)}.")
        if already_scheduled:
            parts.append(f"Уже имеют время: {len(already_scheduled)}.")
        return " ".join(parts)

    @staticmethod
    def _rebalance_snapshot(schedule_id: int) -> dict[str, Any]:
        schedule = database.get_schedule(schedule_id)
        events = [
            {
                "id": item.get("id"),
                "title": item.get("title"),
                "description": item.get("description"),
                "day_index": item.get("day_index"),
                "start_time_in_minutes": item.get("start_time_in_minutes"),
                "end_time_in_minutes": item.get("end_time_in_minutes"),
                "color": item.get("color"),
            }
            for item in schedule.get("events", [])
            if item.get("type", "event") == "event"
        ]
        return {"schedule_id": schedule_id, "period": schedule.get("period", "Week"), "events": events}


    def plan_balanced_load(self, data: dict[str, Any]) -> dict[str, Any]:
        """Build a read-only weekly load-balancing proposal.

        Existing events are distributed by their duration, not merely by their
        count. The method never writes to the database; OrchestratorAgent must
        audit the proposal and ask TaskAgent to commit it atomically.
        """
        schedule = data.get("schedule") if isinstance(data, dict) else None
        if not isinstance(schedule, dict) or schedule.get("period", "Week") != "Week":
            return {"success": False, "changed": False,
                    "message": "Равномерное распределение загруженности сейчас поддерживается для недельного расписания.",
                    "agent": "PlannerAgent"}

        raw_events = data.get("events", [])
        if not isinstance(raw_events, list) or any(not isinstance(item, dict) for item in raw_events):
            return {"success": False, "changed": False,
                    "message": "Не удалось прочитать список событий для перераспределения.",
                    "agent": "PlannerAgent"}
        if not raw_events:
            return {"success": True, "changed": False, "moves": [], "total_events": 0,
                    "message": "В недельном расписании нет событий для перераспределения.",
                    "agent": "PlannerAgent"}

        events: list[dict[str, Any]] = []
        ids: set[int] = set()
        estimated_event_count = 0
        before_loads = [0] * 7
        for source in raw_events:
            if source.get("type", "event") != "event":
                continue
            raw_id = source.get("id")
            raw_day = source.get("day_index")
            raw_start = source.get("start_time_in_minutes")
            raw_end = source.get("end_time_in_minutes")
            try:
                event_id = int(raw_id)
                day = int(raw_day) if raw_day is not None else (int(raw_start) // 1440 if raw_start is not None else -1)
            except (TypeError, ValueError, OverflowError):
                return {"success": False, "changed": False,
                        "message": f"У события «{source.get('title', 'Без названия')}» некорректный ID или день. Ничего не изменено.",
                        "agent": "PlannerAgent"}
            if event_id <= 0 or event_id in ids or not 0 <= day < 7:
                return {"success": False, "changed": False,
                        "message": f"У события «{source.get('title', 'Без названия')}» некорректный или повторяющийся ID либо день. Ничего не изменено.",
                        "agent": "PlannerAgent"}
            ids.add(event_id)

            if (raw_start is None) != (raw_end is None):
                return {"success": False, "changed": False,
                        "message": f"У события «{source.get('title', 'Без названия')}» указан неполный интервал. Уточните время; ничего не изменено.",
                        "agent": "PlannerAgent"}
            start_local = end_local = None
            if raw_start is None:
                duration = self._positive_int(source.get("estimated_duration_minutes"))
                if duration is None:
                    return {"success": False, "changed": False,
                            "message": f"У события «{source.get('title', 'Без названия')}» не указано время или длительность. Чтобы оценить загруженность, укажите длительность; ничего не изменено.",
                            "agent": "PlannerAgent"}
                estimated_event_count += 1
            else:
                try:
                    start, end = int(raw_start), int(raw_end)
                except (TypeError, ValueError, OverflowError):
                    return {"success": False, "changed": False,
                            "message": f"У события «{source.get('title', 'Без названия')}» некорректное время. Ничего не изменено.",
                            "agent": "PlannerAgent"}
                duration = end - start
                if (duration <= 0 or duration > 1440 or start // 1440 != day
                        or (end - 1) // 1440 != day):
                    return {"success": False, "changed": False,
                            "message": f"Интервал события «{source.get('title', 'Без названия')}» выходит за границы дня или некорректен. Ничего не изменено.",
                            "agent": "PlannerAgent"}
                start_local = start % 1440
                end_local = start_local + duration
            before_loads[day] += duration
            events.append({
                "id": event_id,
                "title": str(source.get("title", "Без названия")),
                "description": source.get("description", ""),
                "color": source.get("color"),
                "old_day": day,
                "start_local": start_local,
                "end_local": end_local,
                "duration": duration,
                "raw_start": int(raw_start) if raw_start is not None else None,
                "raw_end": int(raw_end) if raw_end is not None else None,
            })

        if not events:
            return {"success": True, "changed": False, "moves": [], "total_events": 0,
                    "message": "В расписании нет обычных событий для перераспределения.",
                    "agent": "PlannerAgent"}

        # Longest events are placed first. Each next event goes to the day with
        # the lowest resulting total duration; overlaps and day boundaries are
        # checked before a destination is considered.
        ordered = sorted(events, key=lambda item: (-item["duration"], item["old_day"], item["id"]))
        day_loads = [0] * 7
        day_slots: list[list[tuple[int, int]]] = [[] for _ in range(7)]
        assignment: dict[int, int] = {}

        def circular_distance(left: int, right: int) -> int:
            direct = abs(left - right)
            return min(direct, 7 - direct)

        for event in ordered:
            candidates = []
            for day in range(7):
                if event["start_local"] is not None:
                    start_local = int(event["start_local"])
                    end_local = int(event["end_local"])
                    overlaps = any(start_local < other_end and other_start < end_local
                                   for other_start, other_end in day_slots[day])
                    if overlaps:
                        continue
                candidate_loads = list(day_loads)
                candidate_loads[day] += int(event["duration"])
                score = (
                    max(candidate_loads),
                    sum(value * value for value in candidate_loads),
                    candidate_loads[day],
                    len(day_slots[day]),
                    0 if day == int(event["old_day"]) else 1,
                    circular_distance(int(event["old_day"]), day),
                    day,
                )
                candidates.append((score, day))
            if not candidates:
                return {"success": False, "changed": False,
                        "message": f"Не нашёл свободного дня для события «{event['title']}» без пересечения. Ничего не изменено.",
                        "agent": "PlannerAgent"}
            target_day = min(candidates, key=lambda pair: pair[0])[1]
            assignment[int(event["id"])] = target_day
            day_loads[target_day] += int(event["duration"])
            if event["start_local"] is not None:
                day_slots[target_day].append((int(event["start_local"]), int(event["end_local"])))

        before_objective = (max(before_loads), sum(value * value for value in before_loads))
        after_objective = (max(day_loads), sum(value * value for value in day_loads))
        if after_objective >= before_objective:
            assignment = {int(event["id"]): int(event["old_day"]) for event in events}
            day_loads = before_loads

        moves: list[dict[str, Any]] = []
        for event in events:
            target_day = int(assignment[int(event["id"])])
            if target_day == int(event["old_day"]):
                continue
            new_start = target_day * 1440 + int(event["start_local"]) if event["start_local"] is not None else None
            new_end = target_day * 1440 + int(event["end_local"]) if event["end_local"] is not None else None
            moves.append({
                "event_id": int(event["id"]),
                "title": event["title"],
                "from_day": int(event["old_day"]),
                "to_day": target_day,
                "target_day_index": target_day,
                "expected_day_index": int(event["old_day"]),
                "expected_start_time_in_minutes": event["raw_start"],
                "expected_end_time_in_minutes": event["raw_end"],
                "start_time_in_minutes": new_start,
                "end_time_in_minutes": new_end,
                "duration_minutes": int(event["duration"]),
                "color": event["color"],
            })

        return {
            "success": True,
            "changed": bool(moves),
            "moves": moves,
            "total_events": len(events),
            "moved_count": len(moves),
            "before_loads": before_loads,
            "after_loads": day_loads,
            "estimated_duration_event_count": estimated_event_count,
            "agent": "PlannerAgent",
            "message": "План распределения рассчитан по суммарной длительности событий.",
        }

    def run_rebalance(self, data: dict[str, Any]) -> dict[str, Any]:
        try:
            schedule_id = int(data.get("schedule_id"))
            if schedule_id <= 0:
                raise ValueError
        except (TypeError, ValueError, OverflowError):
            return {"success": False, "changed": False, "message": "Выберите корректное расписание.", "agent": "PlannerAgent"}
        try:
            result = database.rebalance_events(
                schedule_id,
                max_events_per_day=int(data.get("max_events_per_day", 1)),
                strategy=str(data.get("strategy", "balanced")),
                scope_color=data.get("scope_color"),
                adjust_time=bool(data.get("adjust_time", False)),
            )
        except (ValueError, RuntimeError, OSError) as exc:
            return {"success": False, "changed": False, "message": str(exc), "agent": "PlannerAgent"}
        result["agent"] = "PlannerAgent"
        result["llm_used"] = False
        result["fallback"] = "deterministic" if self.enable_llm else None
        result["message"] = self._format_rebalance_message(result)
        return result

    def run_rebalance_with_llm(
        self,
        data: dict[str, Any],
        command: str = "",
        version_context: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not self.enable_llm:
            return self.run_rebalance(data)
        trusted_limit = int(data.get("max_events_per_day", 1))
        trusted_strategy = str(data.get("strategy", "balanced"))
        trusted_color = data.get("scope_color")
        adjust_time = bool(data.get("adjust_time", False))
        try:
            schedule_id = int(data.get("schedule_id"))
        except (TypeError, ValueError, OverflowError):
            return {"success": False, "changed": False, "message": "Выберите корректное расписание.", "agent": "PlannerAgent"}

        snapshot = self._rebalance_snapshot(schedule_id)
        try:
            from langchain_core.tools import StructuredTool

            def rebalance_schedule(
                max_events_per_day: int = 1,
                strategy: str = "balanced",
                scope_color: str | None = None,
            ) -> dict[str, Any]:
                if (max_events_per_day != trusted_limit or strategy != trusted_strategy
                        or scope_color != trusted_color):
                    raise ValueError("Модель изменила ограничения, переданные оркестратором.")
                result = self.run_rebalance({
                    "schedule_id": schedule_id,
                    "max_events_per_day": trusted_limit,
                    "strategy": trusted_strategy,
                    "scope_color": trusted_color,
                    "adjust_time": adjust_time,
                })
                if not result.get("success"):
                    raise ValueError(result.get("message", "Не удалось перераспределить события."))
                return result

            tool = StructuredTool.from_function(
                func=rebalance_schedule,
                name="rebalance_schedule",
                description="Перераспределяет только существующие события в пределах утверждённых ограничений. Не создаёт и не удаляет записи.",
                args_schema=RebalanceScheduleArgs,
            )
            from Application.Agents.PlannerAgent.prompts import REBALANCE_PROMPT
            context = make_agent_task(
                instruction="Перераспредели существующие события в пределах утверждённых ограничений через rebalance_schedule.",
                user_request=command,
                context={
                    "schedule_snapshot": snapshot,
                    "version_context": version_context or {},
                    "approved_constraints": {
                        "max_events_per_day": trusted_limit,
                        "strategy": trusted_strategy,
                        "scope_color": trusted_color,
                        "adjust_time": adjust_time,
                        "preserve_ids_titles_colors_and_durations": True,
                        "do_not_touch_deadlines": True,
                    },
                },
                constraints=[
                    "Не меняй лимит событий в день, стратегию и цветовую область.",
                    "Не создавай и не удаляй события; сохраняй ID, названия, цвета и длительности.",
                    "Не изменяй дедлайны и не записывай данные за пределами разрешённой функции.",
                ],
                expected_output="Результат перераспределения с перечнем переносов и итоговым состоянием.",
            )
            result = run_tool_once(
                llm=self._get_llm(),
                tool=tool,
                system_prompt=REBALANCE_PROMPT,
                user_content=json.dumps(context, ensure_ascii=False),
                args_schema=RebalanceScheduleArgs,
                agent_name="planner",
            )
            if not isinstance(result, dict) or not result.get("success"):
                raise AgentRuntimeError("PlannerAgent вернул некорректный результат перераспределения.")
            result["agent"] = "PlannerAgent"
            result["llm_used"] = True
            result["fallback"] = None
            result["message"] = self._format_rebalance_message(result)
            return result
        except Exception as exc:
            import traceback
            trace_event(
                "agent.llm_fallback", agent="PlannerAgent", action="rebalance_schedule",
                schedule_id=schedule_id, error_type=type(exc).__name__, error=str(exc),
                traceback=traceback.format_exc(), fallback="deterministic_after_llm_error",
            )
            print(f"[PlannerAgent] Rebalance fallback: {type(exc).__name__}: {exc}")
            fallback = self.run_rebalance({
                "schedule_id": schedule_id,
                "max_events_per_day": trusted_limit,
                "strategy": trusted_strategy,
                "scope_color": trusted_color,
                "adjust_time": adjust_time,
            })
            fallback["llm_used"] = False
            fallback["fallback"] = "deterministic_after_llm_error"
            fallback["agent_error"] = type(exc).__name__
            return fallback

    @staticmethod
    def _format_rebalance_message(result: dict[str, Any]) -> str:
        if not result.get("success"):
            return str(result.get("message", "Не удалось перераспределить расписание."))
        if not result.get("changed"):
            return str(result.get("message", "Расписание уже соответствует ограничениям."))
        day_names = ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье")
        lines = []
        for move in result.get("moves", []):
            old_day = int(move.get("from_day", 0))
            new_day = int(move.get("to_day", 0))
            title = str(move.get("title", "Без названия"))
            start = move.get("start_time_in_minutes")
            end = move.get("end_time_in_minutes")
            interval = ""
            if start is not None and end is not None:
                start_local, end_local = int(start) % 1440, int(end) % 1440
                end_label = "24:00" if end_local == 0 and int(end) > int(start) else f"{end_local // 60:02d}:{end_local % 60:02d}"
                interval = f" ({start_local // 60:02d}:{start_local % 60:02d}–{end_label})"
            lines.append(f"«{title}»: {day_names[old_day % 7]} → {day_names[new_day % 7]}{interval}")
        selected = "Только выбранные события изменены. " if result.get("selected_color") else ""
        return f"Перераспределил {len(lines)} событий. {selected}Остальные события и дедлайны не менялись.\n" + "\n".join(lines)

    @staticmethod
    def suggest_week_boundary_shift(schedule_id: int) -> dict[str, Any] | None:
        schedule = database.get_schedule(schedule_id)
        if schedule.get("period") not in {"Week", "Month"}:
            return None
        events = [item for item in schedule.get("events", [])
                  if item.get("type", "event") == "event"
                  and "повторяется каждую неделю" in str(item.get("description", "")).casefold()
                  and item.get("day_index") is not None]
        grouped: dict[str, list[dict[str, Any]]] = {}
        for item in events:
            grouped.setdefault(str(item.get("title", "Событие")).casefold(), []).append(item)
        all_events = [item for item in schedule.get("events", [])
                      if item.get("type", "event") == "event" and item.get("day_index") is not None]
        candidates = []
        for series in grouped.values():
            weekdays = {int(item["day_index"]) % 7 for item in series}
            if 0 not in weekdays or 6 not in weekdays:
                continue
            ids = {int(item["id"]) for item in series if item.get("id") is not None}
            for source, offset, source_label, target_label, preference in (
                (6, -1, "воскресенья", "субботу", 0),
                (0, 1, "понедельника", "вторник", 1),
            ):
                moving = [item for item in series if int(item["day_index"]) % 7 == source]
                if not moving:
                    continue
                changes = {}
                collision = False
                for item in moving:
                    target = int(item["day_index"]) + offset
                    limit = 7 if schedule.get("period") == "Week" else 28
                    if not 0 <= target < limit:
                        collision = True
                        break
                    start, end = item.get("start_time_in_minutes"), item.get("end_time_in_minutes")
                    if start is not None and end is not None:
                        shifted_start, shifted_end = int(start) + offset * 1440, int(end) + offset * 1440
                        for other in all_events:
                            if int(other.get("id", -1)) in ids or int(other.get("day_index", -1)) != target:
                                continue
                            other_start, other_end = other.get("start_time_in_minutes"), other.get("end_time_in_minutes")
                            if other_start is not None and other_end is not None and shifted_start < int(other_end) and int(other_start) < shifted_end:
                                collision = True
                                break
                    if collision:
                        break
                    changes[int(item["id"])] = target
                if not collision and changes:
                    candidates.append({"title": series[0].get("title", "Тренировка"),
                                       "source_weekday": source, "target_offset": offset,
                                       "source_label": source_label, "target_label": target_label,
                                       "day_changes": changes, "preference": preference})
        return min(candidates, key=lambda item: (item["preference"], str(item["title"]).casefold())) if candidates else None

    @classmethod
    def move_week_boundary_series(cls, schedule_id: int) -> dict[str, Any]:
        suggestion = cls.suggest_week_boundary_shift(schedule_id)
        if suggestion is None:
            return {"success": False, "changed": False,
                    "message": "Не нашёл безопасный перенос повторяющейся серии.", "agent": "PlannerAgent"}
        moved = database.move_events_by_id(schedule_id, suggestion["day_changes"])
        return {
            "success": True, "changed": bool(moved), "moved_count": len(moved), "events": moved,
            "agent": "PlannerAgent", "llm_used": False,
            "message": (f"Перенёс повторяющуюся серию «{suggestion['title']}» с "
                        f"{suggestion['source_label']} на {suggestion['target_label']}. "
                        "Время, длительность, цвета и ID сохранены."),
        }

    @staticmethod
    def _error(message: str) -> dict[str, Any]:
        return {"agent": "PlannerAgent", "status": "error", "assignments": [], "message": message}
