from __future__ import annotations

import copy
import os
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Any

from flask import Flask, flash, jsonify, redirect, render_template, request, url_for
from dotenv import load_dotenv

# Добавляем корень проекта в путь импорта, чтобы запуск из корня работал стабильно.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from Application.Agents.OrchestratorAgent.Agent import OrchestratorAgent
from Application.Agents.TaskAgent.Agent import TaskAgent
from Application.Agents.common.observability import trace_event, trace_scope
from Application.Database import agent_memory, database, schedule_versions
from Application.Database.database import (
    ensure_data_file,
    load_schedules,
    get_schedule,
    create_schedule,
    delete_schedule,
    add_event,
    get_events,
    get_all_tasks,
    update_item,
    delete_item,
    toggle_schedule_pin,
)
from Application.Database.chat_database import (
    add_chat_message,
    create_chat,
    delete_chat,
    delete_chats_for_schedule,
    get_chat,
    load_chats,
    toggle_chat_pin,
    set_chat_undo,
    clear_chat_undo,
    clear_schedule_undos,
    is_retryable_turn,
)
from Application.Database.model_settings import (
    MODEL_OPTIONS,
    DEFAULT_MODEL_ID,
    canonicalize_model_id,
    get_model_option,
    get_selected_model,
    set_selected_model,
)

SITE_DIR = Path(__file__).resolve().parent
FRONTEND_DIR = SITE_DIR / "Frontend"
load_dotenv(PROJECT_ROOT / ".env", override=False)

# HTML-шаблон и CSS находятся в существующей папке Frontend.
app = Flask(
    __name__,
    template_folder=str(FRONTEND_DIR),
    static_folder=str(FRONTEND_DIR),
    static_url_path="/static",
)
app.secret_key = "dev-only-change-this-key"

orchestrator = OrchestratorAgent()
task_agent = TaskAgent()

PERIOD_LABELS = {"Day": "День", "Week": "Неделя", "Month": "Месяц"}
WEEKDAYS = ["Понедельник", "Вторник", "Среда", "Четверг", "Пятница", "Суббота", "Воскресенье"]
MINUTES_PER_DAY = 1440
PERIOD_LENGTH = {"Day": 1, "Week": 7, "Month": 28}
COLOR_PALETTE = database.BASE_COLOR_PALETTE


def to_minutes(value: str) -> int:
    try:
        parsed = datetime.strptime(value, "%H:%M")
    except (TypeError, ValueError) as exc:
        raise ValueError("Укажите время в формате ЧЧ:ММ.") from exc
    return parsed.hour * 60 + parsed.minute


def build_rows(schedule: dict[str, Any], period: str) -> list[dict[str, Any]]:
    """Строит строки выбранного расписания: события — тонкие интервалы, дедлайны — крестики."""
    if period == "Day":
        labels = ["Сегодня"]
    elif period == "Week":
        labels = WEEKDAYS.copy()
    else:
        labels = [f"День {i}" for i in range(1, 29)]

    storage_period = schedule.get("period", "Week")
    raw_items = schedule.get("events", [])

    def optional_int(value: Any) -> int | None:
        if value is None:
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def date_for_item(item: dict[str, Any]) -> date | None:
        value = item.get("deadline")
        if not value:
            return None
        try:
            return date.fromisoformat(str(value)[:10])
        except (TypeError, ValueError):
            return None

    def explicit_day(item: dict[str, Any]) -> int | None:
        day_index = optional_int(item.get("day_index"))
        max_days = {"Day": 1, "Week": 7, "Month": 28}.get(storage_period, 7)
        if day_index is not None and 0 <= day_index < max_days:
            return day_index
        due = date_for_item(item)
        if due is None:
            return None
        if storage_period == "Week":
            return due.weekday()
        if storage_period == "Month":
            return min(due.day - 1, 27)
        return 0

    has_undated = any(
        item.get("type", "event") == "task"
        and explicit_day(item) is None
        and optional_int(item.get("start_time_in_minutes")) is None
        and optional_int(item.get("end_time_in_minutes")) is None
        for item in raw_items
    )
    no_day_row_index = None
    if has_undated and storage_period in {"Week", "Month"}:
        no_day_row_index = len(labels)
        labels.append("Без даты")

    short_names = {
        "Понедельник": "Пн", "Вторник": "Вт", "Среда": "Ср",
        "Четверг": "Чт", "Пятница": "Пт", "Суббота": "Сб",
        "Воскресенье": "Вс", "Сегодня": "Сегодня", "Без даты": "Без даты",
    }

    result: list[dict[str, Any]] = []
    for row_index, label in enumerate(labels):
        row_items: list[dict[str, Any]] = []
        for item in raw_items:
            is_deadline = item.get("type", "event") == "task"
            start = optional_int(item.get("start_time_in_minutes"))
            end = optional_int(item.get("end_time_in_minutes"))

            if storage_period == "Day":
                item_day = 0
            elif is_deadline:
                item_day = explicit_day(item)
                if item_day is None and start is not None:
                    item_day = start // MINUTES_PER_DAY
                elif item_day is None and end is not None:
                    item_day = max(0, end - 1) // MINUTES_PER_DAY
                if item_day is None:
                    item_day = no_day_row_index if no_day_row_index is not None else 0
            elif start is not None:
                item_day = start // MINUTES_PER_DAY
            elif end is not None:
                item_day = max(0, end - 1) // MINUTES_PER_DAY
            else:
                item_day = optional_int(item.get("day_index"))
                if item_day is None:
                    item_day = 0

            if item_day != row_index:
                continue

            if is_deadline:
                # Дата дедлайна отмечается в конце дня; старые записи с одним
                # временем сохраняют позицию этого времени, а записи без даты
                # и времени показываются по центру строки «Без даты».
                mode = "deadline"
                width_percent = 0
                due_date = date_for_item(item)
                anchor = start if start is not None else end
                if due_date is not None and anchor is not None:
                    local_anchor = anchor if storage_period == "Day" else anchor - row_index * MINUTES_PER_DAY
                    left_percent = round(max(0, min(MINUTES_PER_DAY, local_anchor)) / MINUTES_PER_DAY * 100, 4)
                elif due_date is not None or (optional_int(item.get("day_index")) is not None and anchor is None):
                    left_percent = 97.0
                elif anchor is not None:
                    local_anchor = anchor if storage_period == "Day" else anchor - row_index * MINUTES_PER_DAY
                    left_percent = round(max(0, min(MINUTES_PER_DAY, local_anchor)) / MINUTES_PER_DAY * 100, 4)
                else:
                    left_percent = 50.0
                start_label = "" if start is None else f"{(start % MINUTES_PER_DAY) // 60:02d}:{(start % 60):02d}"
                end_label = "" if end is None else f"{(end % MINUTES_PER_DAY) // 60:02d}:{(end % 60):02d}"
            else:
                valid_range = (
                    start is not None and end is not None
                    and end > start
                    and start // MINUTES_PER_DAY == (end - 1) // MINUTES_PER_DAY
                )
                if valid_range:
                    start_local = start if storage_period == "Day" else start - row_index * MINUTES_PER_DAY
                    end_local = end if storage_period == "Day" else end - row_index * MINUTES_PER_DAY
                    if 0 <= start_local < MINUTES_PER_DAY and 0 < end_local <= MINUTES_PER_DAY:
                        left_percent = round(start_local / MINUTES_PER_DAY * 100, 4)
                        width_percent = round((end_local - start_local) / MINUTES_PER_DAY * 100, 4)
                        mode = "range"
                        start_label = f"{start_local // 60:02d}:{start_local % 60:02d}"
                        end_label = "24:00" if end_local == MINUTES_PER_DAY else f"{end_local // 60:02d}:{end_local % 60:02d}"
                    else:
                        valid_range = False
                if not valid_range:
                    anchor = start if start is not None else end
                    if anchor is None:
                        anchor_local = MINUTES_PER_DAY // 2
                    else:
                        anchor_local = anchor if storage_period == "Day" else anchor - row_index * MINUTES_PER_DAY
                    left_percent = round(max(0, min(MINUTES_PER_DAY, anchor_local)) / MINUTES_PER_DAY * 100, 4)
                    width_percent = 0
                    mode = "marker"
                    start_label = "" if start is None else f"{(start % MINUTES_PER_DAY) // 60:02d}:{(start % 60):02d}"
                    end_label = "" if end is None else f"{(end % MINUTES_PER_DAY) // 60:02d}:{(end % 60):02d}"

            row_items.append({
                **item,
                "mode": mode,
                "start_label": start_label,
                "end_label": end_label,
                "left_percent": left_percent,
                "width_percent": width_percent,
                "deadline_label": str(item.get("deadline") or ""),
                "color": item.get("color") or (database.DEFAULT_DEADLINE_COLOR if is_deadline else database.DEFAULT_EVENT_COLOR),
            })

        result.append({
            "label": label,
            "short_label": short_names.get(label, label.removeprefix("День ")),
            "index": row_index,
            "events": row_items,
        })
    return result

def execute_command(
    schedule: dict[str, Any],
    command: str,
    chat_history: list[dict[str, Any]] | None = None,
    *,
    schedule_version_context: dict[str, Any] | None = None,
    memory_context: dict[str, Any] | None = None,
    chat_id: int | None = None,
) -> dict[str, Any]:
    """Передаёт команду, историю версий и извлечённую память оркестратору."""
    payload = {
        "schedule_id": schedule["id"],
        "command": command,
        "schedule": schedule,
        "chat_history": chat_history or [],
        "memory_context": memory_context or {},
        "chat_id": chat_id,
        "schedule_version_context": schedule_version_context or schedule_versions.get_active_context(schedule["id"]),
    }
    try:
        result = orchestrator.run(payload)
    except Exception as exc:
        app.logger.exception("Ошибка при передаче команды оркестратору")
        return {
            "status": "error",
            "success": False,
            "message": f"Не удалось обработать команду: {exc}",
            "agents_called": [],
        }

    if not isinstance(result, dict):
        app.logger.error("OrchestratorAgent вернул неожиданный ответ: %r", result)
        return {
            "status": "error",
            "success": False,
            "message": "Оркестратор вернул некорректный ответ. Подробности есть в консоли.",
            "agents_called": [],
        }
    return result


def send_command(schedule: dict[str, Any], command: str) -> tuple[bool, str]:
    """Совместимость со старыми HTML/API обработчиками команд с историей версий."""
    before_events = copy.deepcopy(schedule.get("events", []))
    result = execute_command(schedule, command)
    after_events = get_schedule(schedule["id"]).get("events", [])
    schedule_versions.record_change(
        schedule["id"], before_events, after_events,
        reason=command[:240], source="user_request",
    )
    return result.get("status") == "ok", str(
        result.get("message", "Нет сообщения от оркестратора.")
    )


def active_model_id() -> str:
    selected = get_selected_model()
    if selected:
        return selected
    candidate = canonicalize_model_id(os.getenv("CLOUD_MODEL", DEFAULT_MODEL_ID))
    return candidate if candidate in {item["id"] for item in MODEL_OPTIONS} else DEFAULT_MODEL_ID


@app.get("/")
def index():
    try:
        schedules = load_schedules()
    except RuntimeError as exc:
        flash(str(exc), "error")
        schedules = []

    requested_id = request.args.get("schedule_id", type=int)
    selected = next((s for s in schedules if s.get("id") == requested_id), None)

    if selected is None and schedules:
        selected = schedules[0]

    # Период является частью расписания и выбирается только при его создании.
    period = selected.get("period", "Week") if selected else "Week"

    rows = build_rows(selected, period) if selected else []
    
    schedule_period = selected.get("period", "Week") if selected else period
    if schedule_period == "Day":
        day_options = [{"value": 0, "label": "Сегодня"}]
    elif schedule_period == "Week":
        day_options = [{"value": i, "label": name} for i, name in enumerate(WEEKDAYS)]
    else:
        day_options = [{"value": i, "label": f"День {i + 1}"} for i in range(28)]

    schedules = sorted(schedules, key=lambda item: (not item.get("pinned", False), item.get("name", "").lower()))
    chats = load_chats(selected.get("id") if selected else None)
    for chat in chats:
        chat["schedule_name"] = selected.get("name", "Расписание") if selected else "Расписание"
        chat["schedule_period"] = selected.get("period", "Week") if selected else "Week"
        chat["accent_color"] = COLOR_PALETTE[(int(chat.get("id", 1)) - 1) % len(COLOR_PALETTE)]["value"]

    requested_chat_id = request.args.get("chat_id", type=int)
    selected_chat = next((chat for chat in chats if chat.get("id") == requested_chat_id), None)
    if selected_chat is None and chats:
        selected_chat = chats[0]

    # Пустые автоматически созданные диалоги не засоряют список выбора.
    visible_chats = [
        chat for chat in chats
        if chat.get("messages") or chat.get("pinned")
        or (selected_chat and chat.get("id") == selected_chat.get("id"))
    ]
    chat_messages = selected_chat.get("messages", []) if selected_chat else []
    suggested_event_color = (
        database.suggest_next_color(selected.get("id")) if selected else database.DEFAULT_EVENT_COLOR
    )
    suggested_deadline_color = (
        database.suggest_next_color(selected.get("id"), after_color=suggested_event_color)
        if selected else database.DEFAULT_DEADLINE_COLOR
    )
    selected_model_id = active_model_id()
    selected_model = get_model_option(selected_model_id)
    return render_template(
        "index.html",
        schedules=schedules,
        selected=selected,
        period=period,
        schedule_period=schedule_period,
        period_labels=PERIOD_LABELS,
        rows=rows,
        day_options=day_options,
        chats=visible_chats,
        selected_chat=selected_chat,
        chat_messages=chat_messages,
        event_count=sum(1 for item in selected.get("events", []) if item.get("type", "event") == "event") if selected else 0,
        deadline_count=sum(1 for item in selected.get("events", []) if item.get("type") == "task") if selected else 0,
        total_count=len(selected.get("events", [])) if selected else 0,
        backend_url=f"{selected_model['name']} · Cloud.ru",
        model_options=MODEL_OPTIONS,
        selected_model=selected_model,
        selected_model_id=selected_model_id,
        color_palette=COLOR_PALETTE,
        default_event_color=suggested_event_color,
        default_deadline_color=suggested_deadline_color,
        selected_chat_accent=selected_chat.get("accent_color", COLOR_PALETTE[0]["value"]) if selected_chat else COLOR_PALETTE[0]["value"],
    )


@app.post("/chats")
def create_chat_form():
    schedule_id = request.form.get("schedule_id", type=int)
    if not schedule_id:
        flash("Сначала выберите расписание для нового чата.", "error")
        return redirect(url_for("index"))
    try:
        chat = create_chat(schedule_id)
        schedule = get_schedule(schedule_id)
        return redirect(url_for(
            "index",
            schedule_id=schedule_id,
            period=schedule.get("period", "Week"),
            chat_id=chat["id"],
        ))
    except ValueError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index", schedule_id=schedule_id))


@app.post("/chats/<int:chat_id>/pin")
def pin_chat_form(chat_id: int):
    try:
        chat = toggle_chat_pin(chat_id)
        schedule = get_schedule(chat["schedule_id"])
        return redirect(url_for(
            "index",
            schedule_id=chat["schedule_id"],
            period=schedule.get("period", "Week"),
            chat_id=chat_id,
        ))
    except ValueError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))


@app.post("/chats/<int:chat_id>/delete")
def delete_chat_form(chat_id: int):
    try:
        chat = get_chat(chat_id)
        schedule_id = chat["schedule_id"]
        delete_chat(chat_id)
        agent_memory.delete_chat_memory(chat_id)
        flash("Чат удалён.", "success")
        schedule = get_schedule(schedule_id)
        return redirect(url_for(
            "index",
            schedule_id=schedule_id,
            period=schedule.get("period", "Week"),
        ))
    except ValueError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))


def _process_chat_message(
    chat_id: int, command: str, *, retry: bool = False,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str]:
    chat = get_chat(chat_id)
    schedule = get_schedule(chat["schedule_id"])
    clean_command = str(command or "").strip()
    if not clean_command:
        raise ValueError("Введите сообщение.")
    if len(clean_command) > 2000:
        raise ValueError("Сообщение слишком длинное: максимум 2000 символов.")

    messages = chat.get("messages", [])
    if retry:
        last_user_index = next(
            (index for index in range(len(messages) - 1, -1, -1) if messages[index].get("role") == "user"),
            None,
        )
        if not is_retryable_turn(messages, clean_command):
            raise ValueError("Повтор уже недоступен: последняя ошибка не связана с временным сбоем LLM.")
        # Повторяем только подтверждённую неисполненную команду; не добавляем её в историю второй раз.
        assert last_user_index is not None
        history_source = messages[:last_user_index]
    else:
        history_source = messages

    history = [
        {"role": message.get("role"), "content": message.get("content", "")}
        for message in history_source[-32:]
        if message.get("role") in {"user", "assistant", "system"}
    ]
    before_events = copy.deepcopy(schedule.get("events", []))
    version_context = schedule_versions.get_active_context(schedule["id"])
    memory_context = agent_memory.build_context(chat_id, schedule["id"], clean_command)
    if not retry:
        add_chat_message(chat_id, "user", clean_command)
    with trace_scope(
        command=clean_command,
        chat_id=chat_id,
        schedule_id=schedule["id"],
        retry=retry,
        source="chat_api",
    ) as trace_id:
        trace_event(
            "request.context_loaded",
            history_messages=len(history),
            schedule_items=len(schedule.get("events", [])),
            working_state_present=bool(memory_context.get("working_state")),
            pending_action=(memory_context.get("working_state") or {}).get("pending_action")
            if isinstance(memory_context.get("working_state"), dict) else None,
            memory_episode_count=len(memory_context.get("recent_episodes", [])),
        )
        result = execute_command(
            schedule,
            clean_command,
            history,
            schedule_version_context=version_context,
            memory_context=memory_context,
            chat_id=chat_id,
        )
        trace_event(
            "request.orchestrator_result",
            status=result.get("status"),
            intent=result.get("intent"),
            agents_called=result.get("agents_called", []),
            agent_results=result.get("agent_results", []),
            retryable=bool(result.get("retryable")),
        )
        if trace_id:
            result["trace_id"] = trace_id
    updated_schedule = get_schedule(schedule["id"])
    after_events = copy.deepcopy(updated_schedule.get("events", []))
    version_change = None

    if before_events != after_events:
        version_change = schedule_versions.record_change(
            schedule["id"],
            before_events,
            after_events,
            reason=clean_command,
            source="assistant_request",
        )
        clear_schedule_undos(schedule["id"])

    answer = str(result.get("message", "Не удалось получить ответ от оркестратора."))
    metadata = {
        "status": result.get("status", "unknown"),
        "intent": result.get("intent"),
        "agents_called": result.get("agents_called", []),
        "retryable": bool(result.get("retryable")),
        "trace_id": result.get("trace_id"),
    }
    if version_change:
        metadata.update({
            "rollback_version_id": version_change["before_version_id"],
            "schedule_version_id": version_change["after_version_id"],
            "version_label": "Версия до запроса",
        })
        result["rollback_version_id"] = version_change["before_version_id"]
        result["schedule_version_id"] = version_change["after_version_id"]

    add_chat_message(chat_id, "assistant", answer, metadata=metadata)

    # Persistent agent memory: separate working state, long-term preferences and episodes.
    existing_working = memory_context.get("working_state") if isinstance(memory_context, dict) else None
    standalone = OrchestratorAgent._is_standalone_command(clean_command)
    base_request = (
        str(existing_working.get("original_command", "")).strip()
        if isinstance(existing_working, dict) and not standalone else ""
    )
    if result.get("status") in {"clarification_required", "needs_input", "confirmation_required"}:
        merged_request = " ".join(part for part in (base_request, clean_command) if part).strip()
        agent_memory.save_working_state(chat_id, {
            "original_command": merged_request,
            "last_question": answer[:800],
            "intent": result.get("intent"),
            "missing_fields": result.get("missing_fields", []),
            "pending_action": result.get("pending_action")
            or (existing_working.get("pending_action") if isinstance(existing_working, dict) and not standalone else None),
            "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        })
    else:
        # Never let an old clarification leak into a new independent command or a failed call.
        agent_memory.clear_working_state(chat_id)

    before_by_id = {str(item.get("id")): item for item in before_events if isinstance(item, dict) and item.get("id") is not None}
    after_by_id = {str(item.get("id")): item for item in after_events if isinstance(item, dict) and item.get("id") is not None}
    changed_count = sum(
        before_by_id.get(item_id) != after_by_id.get(item_id)
        for item_id in (set(before_by_id) | set(after_by_id))
    )
    agent_memory.record_interaction(
        chat_id=chat_id,
        schedule_id=schedule["id"],
        user_text=clean_command,
        assistant_text=answer,
        intent=result.get("intent") if isinstance(result.get("intent"), dict) else None,
        status=str(result.get("status", "unknown")),
        changed_count=changed_count,
    )
    updated_chat = get_chat(chat_id)
    result["can_undo"] = bool(updated_chat.get("undo"))
    result["schedule_id"] = schedule["id"]
    return updated_chat, updated_schedule, result, answer


@app.post("/api/chats/<int:chat_id>/messages")
def chat_message_api(chat_id: int):
    payload = request.get_json(silent=True) or {}
    command = payload.get("command", "") if isinstance(payload, dict) else ""
    try:
        retry = bool(payload.get("retry"))
        chat, _schedule, result, answer = _process_chat_message(chat_id, command, retry=retry)
        return jsonify({
            "success": result.get("status") == "ok",
            "retryable": bool(result.get("retryable")),
            "message": answer,
            "status": result.get("status", "unknown"),
            "chat_title": chat.get("title", "Новый чат"),
            "chat_id": chat_id,
            "schedule_id": _schedule["id"],
            "can_undo": bool(chat.get("undo")),
            "trace_id": result.get("trace_id"),
            "rollback_version_id": result.get("rollback_version_id"),
            "schedule_version_id": result.get("schedule_version_id"),
        })
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 409 if bool(payload.get("retry")) else 400
    except RuntimeError as exc:
        app.logger.exception("Ошибка при обработке сообщения чата")
        return jsonify({"success": False, "error": str(exc)}), 500


@app.get("/api/schedules/<int:schedule_id>/versions")
def api_list_schedule_versions(schedule_id: int):
    try:
        get_schedule(schedule_id)
        return jsonify({"versions": schedule_versions.list_versions(schedule_id)})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404
    except RuntimeError as exc:
        app.logger.exception("Не удалось прочитать историю расписания")
        return jsonify({"error": str(exc)}), 500


@app.post("/api/schedules/<int:schedule_id>/versions/<int:version_id>/restore")
def api_restore_schedule_version(schedule_id: int, version_id: int):
    payload = request.get_json(silent=True) or {}
    chat_id = payload.get("chat_id") if isinstance(payload, dict) else None
    try:
        schedule = get_schedule(schedule_id)
        if chat_id is not None:
            chat = get_chat(int(chat_id))
            if int(chat.get("schedule_id", 0)) != schedule_id:
                return jsonify({"success": False, "error": "Этот диалог относится к другому расписанию."}), 400

        restored = schedule_versions.restore_version(schedule_id, version_id)
        schedule = get_schedule(schedule_id)
        message = (
            f"Вернул расписание к версии №{version_id}. "
            "Все изменения после неё отменены; дальше работаем с восстановленным состоянием."
            if restored.get("changed") else
            f"Версия №{version_id} уже является текущим состоянием расписания."
        )
        if chat_id is not None:
            add_chat_message(
                int(chat_id),
                "system",
                message,
                metadata={
                    "restored_from_version_id": version_id,
                    "schedule_version_id": restored.get("active_version_id"),
                },
            )
        clear_schedule_undos(schedule_id)
        rows = build_rows(schedule, schedule.get("period", "Week"))
        return jsonify({
            "success": True,
            "message": message,
            "rows": rows,
            "event_count": sum(1 for item in schedule.get("events", []) if item.get("type", "event") == "event"),
            "deadline_count": sum(1 for item in schedule.get("events", []) if item.get("type") == "task"),
            "total_count": len(schedule.get("events", [])),
            "period": schedule.get("period", "Week"),
            "active_version_id": restored.get("active_version_id"),
            "restored_from_version_id": version_id,
        })
    except (ValueError, TypeError) as exc:
        return jsonify({"success": False, "error": str(exc)}), 400
    except RuntimeError as exc:
        app.logger.exception("Не удалось восстановить версию расписания")
        return jsonify({"success": False, "error": str(exc)}), 500


@app.post("/api/chats/<int:chat_id>/undo")
def undo_last_ai_change(chat_id: int):
    try:
        chat = get_chat(chat_id)
        undo_data = chat.get("undo")
        if not isinstance(undo_data, dict):
            return jsonify({"success": False, "error": "Нет последнего изменения, которое можно отменить."}), 404
        schedule_id = int(undo_data.get("schedule_id", chat.get("schedule_id", 0)))
        database.restore_schedule_events(
            schedule_id,
            undo_data.get("before_events"),
            undo_data.get("after_events"),
        )
        clear_chat_undo(chat_id)
        schedule = get_schedule(schedule_id)
        rows = build_rows(schedule, schedule.get("period", "Week"))
        return jsonify({
            "success": True,
            "message": "Последнее изменение секретаря отменено.",
            "can_undo": False,
            "rows": rows,
            "event_count": sum(1 for item in schedule.get("events", []) if item.get("type", "event") == "event"),
            "deadline_count": sum(1 for item in schedule.get("events", []) if item.get("type") == "task"),
            "total_count": len(schedule.get("events", [])),
            "period": schedule.get("period", "Week"),
        })
    except (ValueError, TypeError) as exc:
        try:
            clear_chat_undo(chat_id)
        except ValueError:
            pass
        return jsonify({"success": False, "error": str(exc)}), 409
    except RuntimeError as exc:
        app.logger.exception("Не удалось отменить изменение секретаря")
        return jsonify({"success": False, "error": str(exc)}), 500


@app.post("/chats/<int:chat_id>/messages")
def chat_message_form(chat_id: int):
    command = request.form.get("command", "").strip()
    try:
        chat, schedule, _result, _answer = _process_chat_message(chat_id, command)
    except ValueError as exc:
        flash(str(exc), "error")
    except RuntimeError as exc:
        app.logger.exception("Ошибка при обработке сообщения чата")
        flash(str(exc), "error")
        chat = locals().get("chat", {})
        schedule = locals().get("schedule", {})

    return redirect(url_for(
        "index",
        schedule_id=chat.get("schedule_id") if chat else None,
        period=schedule.get("period", "Week") if schedule else None,
        chat_id=chat_id,
    ))


@app.post("/schedules")
def create_schedule_form():
    try:
        schedule = create_schedule(
            request.form.get("name", ""),
            request.form.get("period", "Week"),
        )
        flash("Расписание создано.", "success")
        return redirect(url_for(
            "index",
            schedule_id=schedule["id"],
            period=schedule["period"],
        ))
    except ValueError as exc:
        flash(str(exc), "error")
        return redirect(url_for("index"))


@app.post("/schedules/<int:schedule_id>/pin")
def pin_schedule_form(schedule_id: int):
    try:
        toggle_schedule_pin(schedule_id)
    except ValueError as exc:
        flash(str(exc), "error")
    return redirect(url_for("index", schedule_id=schedule_id))


@app.post("/schedules/<int:schedule_id>/delete")
def delete_schedule_form(schedule_id: int):
    try:
        delete_schedule(schedule_id)
        delete_chats_for_schedule(schedule_id)
        schedule_versions.delete_schedule_history(schedule_id)
        flash("Расписание и связанные чаты удалены.", "success")
    except ValueError as exc:
        flash(str(exc), "error")

    return redirect(url_for("index"))


@app.post("/events")
def add_event_form():
    raw_id = request.form.get("schedule_id", "")

    try:
        schedule_id = int(raw_id)
        schedule = get_schedule(schedule_id)

        day_index = int(request.form.get("day_index", "0"))
        period = schedule.get("period", "Week")

        if period not in PERIOD_LENGTH:
            raise ValueError("Неизвестный формат расписания.")

        if not 0 <= day_index < PERIOD_LENGTH[period]:
            raise ValueError("Выбранный день не входит в расписание.")

        start_value = request.form.get("start_time", "").strip()
        end_value = request.form.get("end_time", "").strip()
        event_data: dict[str, Any] = {
            "title": request.form.get("title", "").strip(),
            "description": request.form.get("description", "").strip(),
            "day_index": day_index,
            "color": request.form.get("color", database.DEFAULT_EVENT_COLOR).strip(),
        }

        start = to_minutes(start_value) if start_value else None
        end = to_minutes(end_value) if end_value else None
        if start is None or end is None:
            raise ValueError("Для события укажите время начала и окончания.")
        if end <= start:
            raise ValueError("Время окончания должно быть позже времени начала.")
        if start is not None:
            event_data["start_time_in_minutes"] = day_index * MINUTES_PER_DAY + start
        if end is not None:
            event_data["end_time_in_minutes"] = day_index * MINUTES_PER_DAY + end

        before_events = copy.deepcopy(schedule.get("events", []))
        add_event(schedule_id, event_data)
        after_events = get_schedule(schedule_id).get("events", [])
        schedule_versions.record_change(
            schedule_id, before_events, after_events,
            reason=f"Добавлено событие: {event_data['title']}", source="manual_edit",
        )

        flash("Событие добавлено.", "success")
        return redirect(url_for(
            "index",
            schedule_id=schedule_id,
            period=period,
        ))

    except (ValueError, TypeError) as exc:
        flash(str(exc), "error")
        return redirect(url_for("index", schedule_id=raw_id or None))


@app.post("/deadlines")
def add_deadline_form():
    schedule_id = request.form.get("schedule_id", type=int)
    try:
        if not schedule_id:
            raise ValueError("Сначала выберите расписание.")
        schedule_before = get_schedule(schedule_id)
        before_events = copy.deepcopy(schedule_before.get("events", []))
        title = request.form.get("title", "").strip()
        due_date = request.form.get("deadline", "").strip()
        description = request.form.get("description", "").strip()
        color = request.form.get("color", database.DEFAULT_DEADLINE_COLOR).strip()
        if not title:
            raise ValueError("У дедлайна должно быть название.")
        if not due_date:
            raise ValueError("Укажите дату дедлайна.")
        result = task_agent.run({
            "action": "create",
            "schedule_id": schedule_id,
            "title": title,
            "description": description,
            "deadline": due_date,
            "color": color,
        })
        if not result.get("success"):
            raise ValueError(result.get("message", "Не удалось создать дедлайн."))
        after_events = get_schedule(schedule_id).get("events", [])
        schedule_versions.record_change(
            schedule_id, before_events, after_events,
            reason=f"Добавлен дедлайн: {title}", source="manual_edit",
        )
        flash("Дедлайн добавлен.", "success")
    except (ValueError, TypeError) as exc:
        flash(str(exc), "error")
    return redirect(url_for("index", schedule_id=schedule_id))


@app.post("/commands")
def command_form():
    command = request.form.get("command", "").strip()
    schedule_id = request.form.get("schedule_id", type=int)

    try:
        schedule = get_schedule(schedule_id) if schedule_id else None
    except ValueError:
        schedule = None

    if not schedule:
        flash("Сначала создайте или выберите расписание.", "error")
    elif not command:
        flash("Введите команду.", "error")
    else:
        ok, message = send_command(schedule, command)
        flash(message, "success" if ok else "error")
    return redirect(url_for("index", schedule_id=schedule_id, period=request.form.get("period", "Week")))


@app.get("/api/schedules")
def api_list_schedules():
    try:
        return jsonify(load_schedules())
    except RuntimeError as exc:
        app.logger.exception("Не удалось прочитать расписания")
        return jsonify({"error": str(exc)}), 500


@app.post("/api/schedules")
def api_create_schedule():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Тело запроса должно быть JSON-объектом."}), 400
    try:
        schedule = create_schedule(str(data.get("name", "")), str(data.get("period", "Week")))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(schedule), 201


@app.post("/api/command")
def api_command():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Тело запроса должно быть JSON-объектом."}), 400

    try:
        schedule_id = int(data.get("schedule_id"))
    except (TypeError, ValueError):
        return jsonify({"error": "schedule_id должен быть целым числом."}), 400

    command = str(data.get("command", "")).strip()
    if not command:
        return jsonify({"error": "Команда не должна быть пустой."}), 400

    try:
        schedule = get_schedule(schedule_id)
    except ValueError:
        return jsonify({"error": "Расписание не найдено."}), 404

    if not schedule:
        return jsonify({"error": "Расписание не найдено."}), 404
    
    ok, message = send_command(schedule, command)
    return jsonify({"message": message, "ok": ok}), 200 if ok else 501


@app.post("/api/schedules/<int:schedule_id>/pin")
def api_toggle_schedule_pin(schedule_id: int):
    try:
        return jsonify(toggle_schedule_pin(schedule_id))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404


@app.delete("/api/schedules/<int:schedule_id>")
def api_delete_schedule(schedule_id: int):
    try:
        delete_schedule(schedule_id)
        delete_chats_for_schedule(schedule_id)
        schedule_versions.delete_schedule_history(schedule_id)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404
    return jsonify({"success": True})


@app.get("/api/schedules/<int:schedule_id>")
def api_get_schedule(schedule_id: int):
    try:
        return jsonify(get_schedule(schedule_id))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404


@app.get("/api/schedules/<int:schedule_id>/timeline")
def api_get_timeline(schedule_id: int):
    try:
        schedule = get_schedule(schedule_id)
        events = schedule.get("events", [])
        period = schedule.get("period", "Week")
        return jsonify({
            "rows": build_rows(schedule, period),
            "event_count": sum(1 for item in events if item.get("type", "event") == "event"),
            "deadline_count": sum(1 for item in events if item.get("type") == "task"),
            "total_count": len(events),
            "period": period,
        })
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404


@app.get("/api/schedules/<int:schedule_id>/events")
def api_list_events(schedule_id: int):
    try:
        return jsonify(get_events(schedule_id))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 404


@app.patch("/api/schedules/<int:schedule_id>/items/<int:item_id>")
def api_update_timeline_item(schedule_id: int, item_id: int):
    """Сохраняет перетаскивание или изменения из контекстного окна таймлайна."""
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"error": "Тело запроса должно быть JSON-объектом."}), 400

    try:
        before_events = copy.deepcopy(get_schedule(schedule_id).get("events", []))
        item = update_item(schedule_id, item_id, data)
        after_events = get_schedule(schedule_id).get("events", [])
        schedule_versions.record_change(
            schedule_id, before_events, after_events,
            reason=f"Изменён элемент расписания №{item_id}", source="manual_edit",
        )
    except ValueError as exc:
        message = str(exc)
        status_code = 404 if "не найдено" in message.lower() else 400
        return jsonify({"error": message}), status_code
    except RuntimeError as exc:
        app.logger.exception("Не удалось обновить элемент таймлайна")
        return jsonify({"error": str(exc)}), 500

    return jsonify({"success": True, "item": item})


@app.delete("/api/schedules/<int:schedule_id>/items/<int:item_id>")
def api_delete_timeline_item(schedule_id: int, item_id: int):
    """Удаляет обычное событие или задачу по ID."""
    try:
        before_events = copy.deepcopy(get_schedule(schedule_id).get("events", []))
        delete_item(schedule_id, item_id)
        after_events = get_schedule(schedule_id).get("events", [])
        schedule_versions.record_change(
            schedule_id, before_events, after_events,
            reason=f"Удалён элемент расписания №{item_id}", source="manual_edit",
        )
    except ValueError as exc:
        message = str(exc)
        status_code = 404 if "не найдено" in message.lower() else 400
        return jsonify({"error": message}), status_code
    except RuntimeError as exc:
        app.logger.exception("Не удалось удалить элемент таймлайна")
        return jsonify({"error": str(exc)}), 500

    return jsonify({"success": True, "deleted_id": item_id})


@app.get("/api/tasks")
def api_get_tasks():
    raw_schedule_id = request.args.get("schedule_id")
    try:
        schedule_id = int(raw_schedule_id) if raw_schedule_id is not None else None
        tasks = get_all_tasks(schedule_id)
    except (TypeError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify(tasks)


@app.post("/api/task-agent")
def api_task_agent():
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return jsonify({"success": False, "message": "Тело запроса должно быть JSON-объектом."}), 400

    schedule_id = data.get("schedule_id")
    before_events = None
    if schedule_id is not None:
        try:
            before_events = copy.deepcopy(get_schedule(int(schedule_id)).get("events", []))
        except (TypeError, ValueError):
            return jsonify({"success": False, "message": "Расписание не найдено."}), 404
    result = task_agent.run_with_llm(data)
    if before_events is not None and result.get("success"):
        after_events = get_schedule(int(schedule_id)).get("events", [])
        schedule_versions.record_change(
            int(schedule_id), before_events, after_events,
            reason=f"Операция TaskAgent: {data.get('action', 'изменение')}", source="manual_edit",
        )
    return jsonify(result), 200 if result.get("success") else 400


@app.post("/api/settings/model")
def api_select_model():
    payload = request.get_json(silent=True) or {}
    model_id = payload.get("model_id") if isinstance(payload, dict) else None
    try:
        selected = set_selected_model(str(model_id or ""))
        orchestrator.refresh_model()
        task_agent._llm = None
        return jsonify({"success": True, "model": selected})
    except ValueError as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


@app.get("/health")
def health():
    return jsonify({"status": "ok", "service": "secretary-flask"})


if __name__ == "__main__":
    ensure_data_file()
    app.run(host="127.0.0.1", port=5000, debug=True)
