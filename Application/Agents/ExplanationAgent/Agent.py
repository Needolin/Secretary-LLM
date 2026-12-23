from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from Application.Agents.common.runtime import AgentRuntimeError, create_agent_llm, run_tool_once
from Application.Agents.common.contracts import make_agent_task
from Application.Agents.common.observability import trace_event
from Application.Agents.ExplanationAgent.prompts import SYSTEM_PROMPT


class ExplanationArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=10, max_length=1500)


class ExplanationAgent:
    """Формирует пользователю объяснение результатов планирования и проверок."""

    WEEKDAYS = ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье")

    @staticmethod
    def explain_operation_receipts(receipts):
        """Grounded rendering; never let a model invent the success of writes."""
        lines=[]
        for r in receipts:
            item=r["item"];title=item["title"];action=r["action"]
            kind="дедлайн" if item.get("type")=="task" else "событие"
            verb={"create":"Добавил","update":"Изменил","delete":"Удалил"}[action]
            detail=""
            if action != "delete":
                a,b=item.get("start_time_in_minutes"),item.get("end_time_in_minutes")
                clock=lambda t:f"{t%1440//60:02d}:{t%60:02d}"
                if isinstance(a,int):detail=" "+("понедельник вторник среда четверг пятница суббота воскресенье".split()[item.get("day_index",0)%7])+" "+clock(a)+(f"–{clock(b)}" if isinstance(b,int) else "")
                if item.get("deadline"):detail+=" до "+item["deadline"]
            lines.append(f"{verb} {kind} «{title}»{detail}")
        return "; ".join(lines)+"."

    def __init__(self, theme_id_file: str | None = None, *, enable_llm: bool = True) -> None:
        self.theme_id_file = theme_id_file
        self.enable_llm = enable_llm
        self._llm = None

    def run_with_llm(self, data: dict[str, Any], command: str = "") -> dict[str, Any]:
        trace_event(
            "agent.input_received", agent="ExplanationAgent", command=command,
            payload=data,
        )
        result = self.run(data)
        if not self.enable_llm:
            return result

        try:
            from langchain_core.tools import StructuredTool

            def deliver_explanation(message: str) -> dict[str, str]:
                clean = message.strip()
                if not clean:
                    raise ValueError("ExplanationAgent не сформировал ответ.")
                return {"message": clean}

            tool = StructuredTool.from_function(
                func=deliver_explanation,
                name="deliver_explanation",
                description="Передать пользователю краткое объяснение результата планирования или проверки.",
                args_schema=ExplanationArgs,
            )
            context = make_agent_task(
                instruction="Сформулируй понятный ответ пользователю через deliver_explanation на основании проверенного результата.",
                user_request=command[:500],
                context={
                    "canonical_result": {
                        "status": result.get("status"),
                        "message": result.get("message"),
                    },
                    "requested_output": data.get("requested_output"),
                    "facts": data.get("facts"),
                },
                constraints=[
                    "Сохрани все числа, даты, время, названия и факты из canonical_result.",
                    "Не заявляй об успешной записи, если статус операции не ok.",
                    "Не придумывай детали и не пересчитывай данные.",
                ],
                expected_output="Краткое и фактически точное сообщение пользователю.",
            )
            delivered = run_tool_once(
                llm=self._get_llm(),
                tool=tool,
                system_prompt=SYSTEM_PROMPT,
                user_content=json.dumps(context, ensure_ascii=False),
                args_schema=ExplanationArgs,
                agent_name="explanation",
            )
            if not isinstance(delivered, dict) or not delivered.get("message"):
                raise AgentRuntimeError("ExplanationAgent вернул пустое объяснение.")
            candidate = str(delivered["message"]).strip()
            if not self._is_sane_rewrite(candidate, str(result.get("message", ""))):
                trace_event(
                    "agent.output_rejected", agent="ExplanationAgent",
                    reason="rewrite_changed_facts_or_failed_quality_gate",
                    canonical_message=result.get("message"), candidate=candidate,
                )
                return {**result, "llm_used": True, "fallback": "deterministic", "llm_output_rejected": True}
            return {**result, "message": candidate, "llm_used": True}
        except Exception as exc:
            import traceback
            trace_event(
                "agent.llm_fallback", agent="ExplanationAgent", intent=data.get("intent"),
                error_type=type(exc).__name__, error=str(exc),
                traceback=traceback.format_exc(), fallback="deterministic",
            )
            print(f"[{self.__class__.__name__}] LLM fallback: {type(exc).__name__}: {exc}")
            return {**result, "llm_used": False, "fallback": "deterministic", "agent_error": type(exc).__name__}

    @staticmethod
    def _is_sane_rewrite(candidate: str, canonical: str) -> bool:
        candidate = re.sub(r"\s+", " ", candidate).strip()
        canonical = re.sub(r"\s+", " ", canonical).strip()
        if not candidate or len(candidate) > 420 or len(candidate) > max(180, len(canonical) * 1.65):
            return False
        if not re.search(r"[А-Яа-яЁё]", candidate):
            return False
        lowered = candidate.casefold()
        unwanted = (
            "как ии", "как языковая модель", "я являюсь", "я искусственный интеллект",
            "с удовольствием помогу", "надеюсь, это поможет", "вот что я сделал",
            "для вашего удобства", "http://", "https://", "```",
        )
        if any(token in lowered for token in unwanted):
            return False
        if candidate.count("\n") > 1 or candidate.count("!") > 1:
            return False
        if len(re.findall(r"[.!?](?:\s|$)", candidate)) > 3:
            return False

        number_pattern = r"\d+(?::\d+|[-./]\d+)*"
        canonical_numbers = set(re.findall(number_pattern, canonical))
        candidate_numbers = set(re.findall(number_pattern, candidate))
        if candidate_numbers != canonical_numbers:
            return False

        weekdays = ("понедельник", "вторник", "среда", "четверг", "пятница", "суббота", "воскресенье")
        canonical_weekdays = {weekday for weekday in weekdays if weekday in canonical.casefold()}
        candidate_weekdays = {weekday for weekday in weekdays if weekday in lowered}
        if candidate_weekdays != canonical_weekdays:
            return False

        quoted_titles = re.findall(r"[«\"]([^»\"]+)[»\"]", canonical)
        for title in quoted_titles:
            title_tokens = [token.casefold() for token in re.findall(r"[а-яёa-z0-9]+", title)]
            significant_stems = [token[:max(3, len(token) - 2)] for token in title_tokens if len(token) >= 4]
            if significant_stems and not any(stem in lowered for stem in significant_stems):
                return False

        similarity = SequenceMatcher(None, canonical.casefold(), candidate.casefold()).ratio()
        return similarity >= 0.38

    def _get_llm(self):
        if self._llm is None:
            self._llm = create_agent_llm("explanation")
        return self._llm

    def run(self, data: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(data, dict):
            return {"agent": "ExplanationAgent", "status": "error", "message": "Нет данных для объяснения результата."}

        intent = data.get("intent")
        if not isinstance(intent, str) or not intent.strip():
            canonical_message = data.get("message")
            if isinstance(canonical_message, str) and canonical_message.strip():
                return {
                    "agent": "ExplanationAgent",
                    "status": str(data.get("status") or "ok"),
                    "message": canonical_message.strip(),
                }
            operation = data.get("operation_result") or {}
            operation_message = operation.get("message") if isinstance(operation, dict) else None
            return {
                "agent": "ExplanationAgent",
                "status": "error",
                "message": str(operation_message or "Не указан тип операции для формирования объяснения."),
            }
        planner = data.get("planner_result") or {}
        conflict = data.get("conflict_result") or {}

        if not conflict.get("is_valid", True):
            issues = conflict.get("conflicts", [])
            details = []
            for issue in issues[:3] if isinstance(issues, list) else []:
                if not isinstance(issue, dict):
                    continue
                title = str(issue.get("title") or "Запись")
                other = str(issue.get("conflicts_with") or "")
                reason = str(issue.get("reason") or "конфликт интервалов")
                details.append(f"«{title}»" + (f" пересекается с «{other}»" if other else "") + f": {reason}")
            suffix = " " + " ".join(details) if details else ""
            return {
                "agent": "ExplanationAgent",
                "status": "conflict",
                "message": f"Не применил изменения: обнаружено конфликтов — {len(issues) if isinstance(issues, list) else 0}. Ничего не добавлено и не перенесено. Исправьте интервалы и повторите запрос." + suffix,
            }

        if intent == "assign_distinct_event_colors":
            operation = data.get("operation_result") or {}
            if not operation.get("success"):
                return {
                    "agent": "ExplanationAgent", "status": "error",
                    "message": str(operation.get("message") or "Не удалось назначить разные цвета."),
                }
            count = int(operation.get("updated_count", len(operation.get("events", []))) or 0)
            distinct_count = int(data.get("distinct_color_count", count) or 0)
            if count <= 0 or distinct_count != count:
                return {
                    "agent": "ExplanationAgent", "status": "error",
                    "message": "Не удалось подтвердить, что каждому событию назначен отдельный цвет.",
                }
            return {
                "agent": "ExplanationAgent", "status": "ok",
                "message": f"Назначил {distinct_count} разных цветов {count} событиям.",
            }

        if intent == "recolor_events":
            operation = data.get("operation_result") or {}
            if not operation.get("success"):
                return {
                    "agent": "ExplanationAgent",
                    "status": "error",
                    "message": str(operation.get("message") or "Не удалось изменить цвет событий."),
                }

            count = int(operation.get("updated_count", len(operation.get("events", []))) or 0)
            if count <= 0:
                return {
                    "agent": "ExplanationAgent",
                    "status": "ok",
                    "message": "Подходящих событий не найдено; расписание не менял.",
                }

            color_names = {
                "#FB923C": "оранжевый", "#A78BFA": "фиолетовый", "#38BDF8": "голубой",
                "#2DD4BF": "бирюзовый", "#4ADE80": "зелёный", "#FACC15": "жёлтый",
                "#FB7185": "коралловый", "#F472B6": "розовый",
            }
            color = str(data.get("color", "")).upper()
            color_name = color_names.get(color, "выбранный цвет")
            scope = str(data.get("scope") or "").strip()
            scope_mode = data.get("scope_mode")
            if scope_mode == "title_exact" and scope:
                target = f'с названием «{scope}»'
            elif scope_mode == "related" and scope:
                target = f'по теме «{scope}»'
            else:
                target = ""
            target_text = f" {target}" if target else ""
            message = (
                f"Перекрасил {count} {self._plural_ru(count, ('событие', 'события', 'событий'))}"
                f"{target_text} в {color_name}."
            )
            return {"agent": "ExplanationAgent", "status": "ok", "message": message}

        if intent in {"create_events", "create_multiple_events"}:
            operation = data.get("operation_result") or {}
            if not operation.get("success"):
                return {
                    "agent": "ExplanationAgent",
                    "status": "error",
                    "message": str(operation.get("message") or "Не удалось сохранить события. Расписание не изменено."),
                }

            created = operation.get("events", [])
            if not isinstance(created, list):
                created = []
            if created:
                details = []
                for item in created[:8]:
                    day = self._day_label(item.get("day_index"), data.get("schedule", {}))
                    start = self._time(item.get("start_time_in_minutes", 0))
                    end_absolute = int(item.get("end_time_in_minutes", 0))
                    end = "24:00" if end_absolute > 0 and end_absolute % 1440 == 0 else self._time(end_absolute)
                    details.append(
                        f"«{item.get('title', 'Событие')}» — {day} {start}–{end}"
                    )
                count = len(created)
                message = (
                    f"Добавил {count} {self._plural_ru(count, ('событие', 'события', 'событий'))}: "
                    + "; ".join(details) + ". Это события с временем, а не дедлайны."
                )
                if len(created) > len(details):
                    message += f" Ещё {len(created) - len(details)} событий."
            else:
                message = "Все указанные события уже есть в расписании; повторные записи не создавал."

            duplicates = int(operation.get("duplicates_skipped", 0) or 0)
            replaced = int(operation.get("replaced_count", 0) or 0)
            if duplicates:
                message += f" Повторных записей пропущено: {duplicates}."
            if replaced:
                message += f" Заменено прежних повторяющихся записей: {replaced}."
            return {"agent": "ExplanationAgent", "status": "ok", "message": message}

        if intent == "rebalance_schedule":
            operation = data.get("operation_result") or {}
            if not operation.get("success"):
                return {
                    "agent": "ExplanationAgent",
                    "status": "error",
                    "message": str(operation.get("message") or "Не удалось перераспределить расписание. Изменения не применены."),
                }

            plan = data.get("planner_result") or {}
            moves = plan.get("moves", []) if isinstance(plan, dict) else []
            if not moves:
                return {
                    "agent": "ExplanationAgent",
                    "status": "ok",
                    "message": "Расписание уже распределено достаточно равномерно по суммарной длительности событий. Ничего менять не пришлось; дедлайны не затронуты.",
                }

            details = []
            for move in moves[:8]:
                if not isinstance(move, dict):
                    continue
                old_day = self._day_label(move.get("from_day"), data.get("schedule", {}))
                new_day = self._day_label(move.get("to_day"), data.get("schedule", {}))
                start = move.get("start_time_in_minutes")
                end = move.get("end_time_in_minutes")
                interval = ""
                if start is not None and end is not None:
                    start_local = int(start) % 1440
                    end_absolute = int(end)
                    end_local = end_absolute % 1440
                    end_label = "24:00" if end_local == 0 and end_absolute > int(start) else self._time(end_local)
                    interval = f", {self._time(start_local)}–{end_label}"
                details.append(f"«{move.get('title', 'Событие')}»: {old_day} → {new_day}{interval}")

            before_loads = plan.get("before_loads", [])
            after_loads = plan.get("after_loads", [])
            load_summary = ""
            if isinstance(before_loads, list) and isinstance(after_loads, list) and len(after_loads) == 7:
                after_labels = []
                for index, minutes in enumerate(after_loads):
                    value = int(minutes or 0)
                    if value:
                        day = self._day_label(index, data.get("schedule", {}))
                        hours, remainder = divmod(value, 60)
                        duration = f"{hours} ч" + (f" {remainder} мин" if remainder else "" ) if hours else f"{remainder} мин"
                        after_labels.append(f"{day} — {duration}")
                if after_labels:
                    load_summary = " Нагрузка по дням: " + "; ".join(after_labels) + "."

            moved_count = int(operation.get("moved_count", len(moves)) or 0)
            message = (
                f"Перераспределил {moved_count} {self._plural_ru(moved_count, ('событие', 'события', 'событий'))}, "
                "чтобы равномернее распределить суммарную длительность занятий по неделе. "
                "Названия, цвета, время суток и длительности сохранены; дедлайны не менял."
            )
            if details:
                message += " " + "; ".join(details) + "."
            estimated_count = int(plan.get("estimated_duration_event_count", 0) or 0)
            if estimated_count:
                noun = self._plural_ru(estimated_count, ("события", "событий", "событий"))
                message += f" Для {estimated_count} {noun} использована указанная оценочная длительность."
            if len(moves) > len(details):
                message += f" Ещё переносов: {len(moves) - len(details)}."
            message += load_summary
            return {"agent": "ExplanationAgent", "status": "ok", "message": message}

        if intent == "move_event":
            operation = data.get("operation_result") or {}
            if not operation.get("success"):
                return {
                    "agent": "ExplanationAgent",
                    "status": "error",
                    "message": str(operation.get("message") or "Не удалось перенести событие. Расписание не изменено."),
                }
            event = operation.get("event") or {}
            before = operation.get("before") or {}
            old_day = self._day_label(before.get("day_index"), data.get("schedule", {}))
            new_day = self._day_label(event.get("day_index"), data.get("schedule", {}))
            old_start = self._time(before.get("start_time_in_minutes", 0))
            old_end = self._time(before.get("end_time_in_minutes", 0))
            new_start = self._time(event.get("start_time_in_minutes", 0))
            end_absolute = int(event.get("end_time_in_minutes", 0))
            new_end = "24:00" if end_absolute > 0 and end_absolute % 1440 == 0 else self._time(end_absolute)
            message = (
                f"Перенёс «{event.get('title', 'Событие')}»: "
                f"{old_day} {old_start}–{old_end} → {new_day} {new_start}–{new_end}. "
                "ID, цвет и длительность сохранены."
            )
            return {"agent": "ExplanationAgent", "status": "ok", "message": message}

        if intent == "check_load":
            rows = planner.get("load", [])
            if not rows:
                message = "Пока нет событий с временными интервалами, поэтому загрузку оценить нечего."
            else:
                busiest = max(rows, key=lambda row: row.get("load_percent", 0))
                message = (
                    f"Проверил расписание. Самый загруженный день — {self._day_label(busiest.get('day_index'), data.get('schedule', {}))}: "
                    f"занято {busiest['busy_minutes'] // 60} ч {busiest['busy_minutes'] % 60:02d} мин "
                    f"({busiest['load_percent']}% рабочего окна)."
                )
                if busiest.get("load_percent", 0) >= 85:
                    message += " Это плотный день — лучше оставить резерв."
            return {"agent": "ExplanationAgent", "status": "ok", "message": message}

        if intent == "plan_events":
            creations = planner.get("event_creations", [])
            requested = planner.get("requested_count", len(creations))
            unscheduled = planner.get("unscheduled_events", [])
            title = str((creations[0].get("title") if creations else data.get("event_request", {}).get("title")) or "события")
            duration = planner.get("duration_minutes")
            if creations:
                message = f"Подготовил {len(creations)} из {requested} событий «{title}»."
                preview = creations[:7]
                places = [
                    f"{self._day_label(item.get('day_index'), data.get('schedule', {}))} "
                    f"{self._time(item.get('start_time_in_minutes'))}–{self._time(item.get('end_time_in_minutes'))}"
                    for item in preview
                ]
                message += " " + "; ".join(places) + "."
                if duration:
                    message += f" Длительность каждого — {duration // 60} ч {duration % 60:02d} мин."
            else:
                message = planner.get("message", "Не удалось подобрать интервалы для новых событий.")
            if unscheduled:
                message += f" Не удалось разместить: {len(unscheduled)}."
                for item in unscheduled[:3]:
                    message += f" {self._day_label(item.get('day_index'), data.get('schedule', {}))}: {item.get('reason', 'нет свободного окна')}"
            return {"agent": "ExplanationAgent", "status": "ok" if creations else "needs_input", "message": message}

        assignments = planner.get("assignments", [])
        needs_duration = planner.get("needs_duration", [])
        overdue = planner.get("overdue", [])
        unscheduled = planner.get("unscheduled", [])
        invalid_tasks = planner.get("invalid_tasks", [])
        invalid_events = planner.get("invalid_events", [])
        already = planner.get("already_scheduled", [])

        if not assignments and not (needs_duration or overdue or unscheduled or invalid_tasks or invalid_events or already):
            message = "В расписании нет дедлайнов, которым нужно назначить время."
        elif not assignments and already and not (needs_duration or overdue or unscheduled or invalid_tasks or invalid_events):
            message = "Подходящие дедлайны уже имеют назначенное время — расписание оставил без изменений."
        elif assignments:
            count = len(assignments)
            message = f"Подготовил план: размещено {count} {self._plural_ru(count, ('дедлайн', 'дедлайна', 'дедлайнов'))}."
            blocks = [
                f"«{item['title']}» — {self._day_label(item.get('day_index'), data.get('schedule', {}))}, "
                f"{self._time(item['start_time_in_minutes'])}–{self._time(item['end_time_in_minutes'])}"
                for item in assignments[:5]
            ]
            message += " " + ", ".join(blocks) + "."
            if len(assignments) > len(blocks):
                message += f" Ещё {len(assignments) - len(blocks)} — в остальных днях."
        else:
            message = "Пока не удалось безопасно разместить новые дедлайны."

        if needs_duration:
            message += f" У {len(needs_duration)} дедлайнов не указана длительность — добавьте её, чтобы их можно было разместить."
        if overdue:
            message += f" {len(overdue)} дедлайнов уже просрочено."
        if unscheduled:
            message += f" Для {len(unscheduled)} дедлайнов не нашлось свободного окна до срока."
        if invalid_tasks:
            message += f" У {len(invalid_tasks)} дедлайнов некорректные данные или неполный интервал — исправьте их перед планированием."
        if invalid_events:
            message += f" У {len(invalid_events)} событий некорректные или неполные интервалы — проверьте их перед планированием."
        if already and assignments:
            message += f" Ещё {len(already)} уже имеют назначенное время и оставлены без изменений."
        return {"agent": "ExplanationAgent", "status": "ok", "message": message}

    @classmethod
    def _day_label(cls, day_index: Any, schedule: Any) -> str:
        try:
            index = int(day_index)
        except (TypeError, ValueError):
            return "день не указан"
        period = schedule.get("period", "Week") if isinstance(schedule, dict) else "Week"
        if period == "Day":
            return "сегодня"
        if period == "Week" and 0 <= index < len(cls.WEEKDAYS):
            return cls.WEEKDAYS[index]
        return f"день {index + 1}"

    @staticmethod
    def _time(minutes: int) -> str:
        local = int(minutes) % 1440
        return f"{local // 60:02d}:{local % 60:02d}"

    @staticmethod
    def _plural_ru(number: int, forms: tuple[str, str, str]) -> str:
        value = abs(int(number))
        last_two = value % 100
        last = value % 10
        if 11 <= last_two <= 14:
            return forms[2]
        if last == 1:
            return forms[0]
        if 2 <= last <= 4:
            return forms[1]
        return forms[2]
