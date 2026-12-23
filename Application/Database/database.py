from __future__ import annotations

import json
import threading
from datetime import date
from pathlib import Path
from typing import Any


DATABASE_DIR = Path(__file__).resolve().parent
SCHEDULES_FILE = DATABASE_DIR / "schedules.json"
_LOCK = threading.RLock()
VALID_PERIODS = {"Day", "Week", "Month"}
VALID_PRIORITIES = {"low", "medium", "high"}
VALID_STATUSES = {"pending", "in_progress", "completed"}
VALID_EVENT_TYPES = {"event", "task"}
BASE_COLOR_PALETTE = [
    {"name": "Лавандовый", "value": "#A78BFA"},
    {"name": "Голубой", "value": "#38BDF8"},
    {"name": "Бирюзовый", "value": "#2DD4BF"},
    {"name": "Мятный", "value": "#4ADE80"},
    {"name": "Жёлтый", "value": "#FACC15"},
    {"name": "Оранжевый", "value": "#FB923C"},
    {"name": "Коралловый", "value": "#FB7185"},
    {"name": "Розовый", "value": "#F472B6"},
]
ALLOWED_COLORS = {item["value"].lower() for item in BASE_COLOR_PALETTE}
DEFAULT_EVENT_COLOR = "#38BDF8"
DEFAULT_DEADLINE_COLOR = "#F472B6"
LEGACY_COLOR_MAP = {
    "#55A7CF": DEFAULT_EVENT_COLOR,
    "#5875C7": "#38BDF8",
    "#8B6BC8": "#A78BFA",
    "#D46FA5": DEFAULT_DEADLINE_COLOR,
    "#E35D6A": "#FB7185",
    "#E99546": "#FB923C",
    "#D8B84D": "#FACC15",
    "#62A96B": "#4ADE80",
    "#4FCDB8": "#2DD4BF",
    "#4DF6D2": "#2DD4BF",
    "#5B8DEF": "#38BDF8",
    "#9273F5": "#A78BFA",
    "#E879C4": DEFAULT_DEADLINE_COLOR,
    "#FF4FD8": DEFAULT_DEADLINE_COLOR,
    "#E76A6A": "#FB7185",
    "#E9A15A": "#FB923C",
    "#D6B94D": "#FACC15",
    "#A3E635": "#4ADE80",
    "#72B77A": "#4ADE80",
}


def _next_palette_color(items: list[dict[str, Any]]) -> str:
    """Выбирает наименее использованный цвет; новые записи не становятся все голубыми."""
    palette = [item["value"] for item in BASE_COLOR_PALETTE]
    counts = {color: 0 for color in palette}
    for item in items:
        value = str(item.get("color", "")).upper()
        if value in counts:
            counts[value] += 1
    minimum = min(counts.values())
    start = len(items) % len(palette)
    for offset in range(len(palette)):
        candidate = palette[(start + offset) % len(palette)]
        if counts[candidate] == minimum:
            return candidate
    return palette[0]


# ---------------------------------------------------------------------
# Общие функции хранения
# ---------------------------------------------------------------------

def _ensure_data_file_unlocked() -> None:
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)
    if not SCHEDULES_FILE.exists():
        SCHEDULES_FILE.write_text("[]\n", encoding="utf-8")


def _save_unlocked(schedules: list[dict[str, Any]]) -> None:
    _ensure_data_file_unlocked()
    temporary_file = SCHEDULES_FILE.with_suffix(".json.tmp")
    content = json.dumps(schedules, ensure_ascii=False, indent=2) + "\n"
    temporary_file.write_text(content, encoding="utf-8")
    temporary_file.replace(SCHEDULES_FILE)


def _load_unlocked() -> list[dict[str, Any]]:
    """Загружает расписания и мягко обновляет старые события до нового формата."""
    _ensure_data_file_unlocked()

    try:
        schedules = json.loads(SCHEDULES_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError("Файл schedules.json содержит некорректный JSON.") from exc

    if not isinstance(schedules, list) or any(not isinstance(s, dict) for s in schedules):
        raise RuntimeError("В schedules.json должен находиться список расписаний.")

    changed = False
    for schedule in schedules:
        if "pinned" not in schedule or not isinstance(schedule.get("pinned"), bool):
            schedule["pinned"] = False
            changed = True
        events = schedule.get("events")
        if events is None:
            schedule["events"] = []
            events = schedule["events"]
            changed = True
        if not isinstance(events, list):
            raise RuntimeError("Поле events каждого расписания должно быть списком.")

        used_ids: set[int] = set()
        for event in events:
            if not isinstance(event, dict):
                raise RuntimeError("Каждый элемент events должен быть объектом.")

            event_type = event.get("type")
            if event_type not in VALID_EVENT_TYPES:
                event["type"] = "event"
                event_type = "event"
                changed = True

            # Дополняем старые задачи полями, которые появились в новой версии.
            if event_type == "task":
                task_defaults = {
                    "description": "",
                    "deadline": None,
                    "priority": "medium",
                    "status": "pending",
                }
                for field, default in task_defaults.items():
                    if field not in event:
                        event[field] = default
                        changed = True

                # Задача может иметь интервал целиком, только начало, только конец
                # или не иметь назначенного времени вообще. Последние варианты
                # отображаются квадратным маркером на таймлайне.

            try:
                event_id = int(event.get("id"))
            except (TypeError, ValueError):
                event_id = 0

            if event_id <= 0 or event_id in used_ids:
                event_id = max(used_ids, default=0) + 1
                while event_id in used_ids:
                    event_id += 1
                event["id"] = event_id
                changed = True
            elif event.get("id") != event_id:
                event["id"] = event_id
                changed = True

            if event.get("type") == "task":
                default_color = DEFAULT_DEADLINE_COLOR
            else:
                default_color = DEFAULT_EVENT_COLOR
            current_color = event.get("color")
            migrated_color = LEGACY_COLOR_MAP.get(
                str(current_color).upper(),
                str(current_color).upper() if isinstance(current_color, str) else default_color,
            )
            if migrated_color.lower() not in ALLOWED_COLORS:
                migrated_color = default_color
            if current_color != migrated_color:
                event["color"] = migrated_color
                changed = True

            used_ids.add(event_id)

    if changed:
        _save_unlocked(schedules)

    return schedules


def _normalise_id(value: Any, field_name: str = "ID") -> int:
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        raise ValueError(f"{field_name} должен быть целым числом.")
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name} должен быть целым числом.") from exc
    if result <= 0:
        raise ValueError(f"{field_name} должен быть положительным числом.")
    return result


def _find_schedule(schedules: list[dict[str, Any]], schedule_id: Any) -> dict[str, Any]:
    wanted_id = _normalise_id(schedule_id, "ID расписания")
    for schedule in schedules:
        try:
            if int(schedule.get("id")) == wanted_id:
                return schedule
        except (TypeError, ValueError):
            continue
    raise ValueError(f"Расписание с ID {wanted_id} не найдено.")


def _find_event(
    schedule: dict[str, Any],
    event_id: Any,
    *,
    event_type: str | None = None,
) -> dict[str, Any]:
    wanted_id = _normalise_id(event_id, "ID события")
    for event in schedule.get("events", []):
        try:
            matches_id = int(event.get("id")) == wanted_id
        except (TypeError, ValueError):
            matches_id = False
        if matches_id and (event_type is None or event.get("type") == event_type):
            return event
    if event_type == "task":
        raise ValueError(f"Задача с ID {wanted_id} не найдена в этом расписании.")
    raise ValueError(f"Событие с ID {wanted_id} не найдено в этом расписании.")


def _next_event_id(events: list[dict[str, Any]]) -> int:
    ids = []
    for event in events:
        try:
            ids.append(int(event.get("id", 0)))
        except (TypeError, ValueError):
            continue
    return max(ids, default=0) + 1


def _validate_time_range(data: dict[str, Any], *, required: bool) -> tuple[int, int] | None:
    start_value = data.get("start_time_in_minutes")
    end_value = data.get("end_time_in_minutes")

    if start_value is None and end_value is None and not required:
        return None
    if start_value is None or end_value is None:
        raise ValueError(
            "Укажите и start_time_in_minutes, и end_time_in_minutes."
        )

    if any(
        isinstance(value, bool) or (isinstance(value, float) and not value.is_integer())
        for value in (start_value, end_value)
    ):
        raise ValueError("Время должно быть указано в минутах целыми числами.")
    try:
        start = int(start_value)
        end = int(end_value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Время должно быть указано в минутах целыми числами.") from exc

    if start < 0 or end <= start:
        raise ValueError("Время события указано некорректно.")
    if start // 1440 != (end - 1) // 1440:
        raise ValueError("Событие или задача не могут пересекать полночь.")
    return start, end


def _validate_optional_time_fields(
    data: dict[str, Any],
    schedule: dict[str, Any],
) -> dict[str, int]:
    """Проверяет время элемента: обе границы, одна граница или ни одной."""
    start_value = data.get("start_time_in_minutes")
    end_value = data.get("end_time_in_minutes")

    if start_value is not None and end_value is not None:
        time_range = _validate_time_range(data, required=True)
        assert time_range is not None
        _validate_range_in_schedule(time_range, schedule)
        return {
            "start_time_in_minutes": time_range[0],
            "end_time_in_minutes": time_range[1],
        }

    period_limit = {
        "Day": 1440,
        "Week": 7 * 1440,
        "Month": 28 * 1440,
    }.get(schedule.get("period", "Week"))
    result: dict[str, int] = {}

    for field, value in (
        ("start_time_in_minutes", start_value),
        ("end_time_in_minutes", end_value),
    ):
        if value is None:
            continue
        if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
            raise ValueError("Время должно быть указано в минутах целыми числами.")
        try:
            minute = int(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Время должно быть указано в минутах целыми числами.") from exc

        upper_bound = period_limit if field == "end_time_in_minutes" else (period_limit - 1 if period_limit else None)
        if minute < 0 or (upper_bound is not None and minute > upper_bound):
            raise ValueError("Время выходит за пределы выбранного расписания.")
        result[field] = minute

    return result


def _validate_task_day_index(value: Any, schedule: dict[str, Any]) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        raise ValueError("day_index должен быть целым числом.")
    try:
        day_index = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("day_index должен быть целым числом.") from exc
    day_count = {"Day": 1, "Week": 7, "Month": 28}.get(schedule.get("period", "Week"), 7)
    if not 0 <= day_index < day_count:
        raise ValueError("day_index выходит за пределы выбранного расписания.")
    return day_index

def _validate_range_in_schedule(time_range: tuple[int, int] | None, schedule: dict[str, Any]) -> None:
    if time_range is None:
        return
    period_minutes = {"Day": 1440, "Week": 7 * 1440, "Month": 28 * 1440}.get(
        schedule.get("period", "Week")
    )
    if period_minutes is not None and time_range[1] > period_minutes:
        raise ValueError("Время выходит за пределы выбранного расписания.")


def _is_valid_color(value: Any) -> bool:
    return isinstance(value, str) and value.lower() in ALLOWED_COLORS


def _validate_color(value: Any, default: str) -> str:
    if value is None or value == "":
        return default
    if not _is_valid_color(value):
        raise ValueError("Выберите цвет из доступной неоновой палитры.")
    return value.upper()


# ---------------------------------------------------------------------
# Расписания
# ---------------------------------------------------------------------

def ensure_data_file() -> None:
    with _LOCK:
        _ensure_data_file_unlocked()


def load_schedules() -> list[dict[str, Any]]:
    with _LOCK:
        return _load_unlocked()


def save_schedules(schedules: list[dict[str, Any]]) -> None:
    if not isinstance(schedules, list):
        raise ValueError("Расписания должны передаваться в виде списка.")
    with _LOCK:
        # После сохранения следующий load добавит type и id для старых событий.
        _save_unlocked(schedules)


def get_all_schedules() -> list[dict[str, Any]]:
    return load_schedules()


def get_schedule(schedule_id: int) -> dict[str, Any]:
    with _LOCK:
        schedules = _load_unlocked()
        return _find_schedule(schedules, schedule_id)


def suggest_next_color(schedule_id: int, after_color: str | None = None) -> str:
    """Returns a balanced palette color for the next manually created item."""
    with _LOCK:
        schedules = _load_unlocked()
        schedule = _find_schedule(schedules, schedule_id)
        items = list(schedule.get("events", []))
        if after_color and _is_valid_color(after_color):
            items.append({"color": after_color})
        return _next_palette_color(items)


def restore_schedule_events(
    schedule_id: int,
    before_events: list[dict[str, Any]],
    expected_current_events: list[dict[str, Any]],
) -> dict[str, Any]:
    """Восстанавливает список записей, только если он не менялся после снимка."""
    if not isinstance(before_events, list) or not isinstance(expected_current_events, list):
        raise ValueError("Некорректный снимок расписания для отмены.")

    with _LOCK:
        schedules = _load_unlocked()
        schedule = _find_schedule(schedules, schedule_id)
        current_events = schedule.get("events", [])
        if current_events != expected_current_events:
            raise ValueError(
                "Расписание уже изменилось после последнего действия секретаря. "
                "Отмена не выполнена, чтобы не затронуть новые изменения."
            )
        schedule["events"] = json.loads(json.dumps(before_events, ensure_ascii=False))
        _save_unlocked(schedules)
        return schedule


def create_schedule(name: str, period: str = "Week") -> dict[str, Any]:
    name = str(name or "").strip()
    if not name:
        raise ValueError("Название расписания не может быть пустым.")
    if period not in VALID_PERIODS:
        raise ValueError("Период должен быть Day, Week или Month.")

    with _LOCK:
        schedules = _load_unlocked()
        schedule_ids = []
        for item in schedules:
            try:
                schedule_ids.append(int(item.get("id", 0)))
            except (TypeError, ValueError):
                continue
        schedule = {
            "id": max(schedule_ids, default=0) + 1,
            "name": name,
            "period": period,
            "pinned": False,
            "events": [],
        }
        schedules.append(schedule)
        _save_unlocked(schedules)
        return schedule


def update_schedule(schedule_id: int, changes: dict[str, Any]) -> dict[str, Any]:
    allowed_fields = {"name", "pinned"}
    if not changes:
        raise ValueError("Не указаны изменения.")
    if set(changes) - allowed_fields:
        raise ValueError("Период расписания фиксируется при создании. Можно менять только name и pinned.")

    with _LOCK:
        schedules = _load_unlocked()
        schedule = _find_schedule(schedules, schedule_id)

        if "name" in changes:
            name = str(changes["name"] or "").strip()
            if not name:
                raise ValueError("Название расписания не может быть пустым.")
            schedule["name"] = name

        if "pinned" in changes:
            if not isinstance(changes["pinned"], bool):
                raise ValueError("pinned должен быть логическим значением.")
            schedule["pinned"] = changes["pinned"]

        _save_unlocked(schedules)
        return schedule


def toggle_schedule_pin(schedule_id: int) -> dict[str, Any]:
    with _LOCK:
        schedules = _load_unlocked()
        schedule = _find_schedule(schedules, schedule_id)
        schedule["pinned"] = not bool(schedule.get("pinned", False))
        _save_unlocked(schedules)
        return dict(schedule)


def delete_schedule(schedule_id: int) -> None:
    with _LOCK:
        schedules = _load_unlocked()
        schedule = _find_schedule(schedules, schedule_id)
        schedules.remove(schedule)
        _save_unlocked(schedules)


# ---------------------------------------------------------------------
# События расписаний (type = "event")
# ---------------------------------------------------------------------

def get_events(schedule_id: int) -> list[dict[str, Any]]:
    with _LOCK:
        schedule = _find_schedule(_load_unlocked(), schedule_id)

        return [
            dict(item)
            for item in schedule.get("events", [])
            if item.get("type", "event") == "event"
        ]


def get_schedule_items(
    schedule_id: int | None = None,
    item_type: str = "all",
) -> list[dict[str, Any]]:
    """Return tasks, events, or both, optionally from one schedule.

    Each returned item is a copy and includes its parent ``schedule_id``.
    The parent ID is not written into the JSON item itself.
    """
    if item_type not in {"task", "event", "all"}:
        raise ValueError("item_type должен быть task, event или all.")

    with _LOCK:
        schedules = _load_unlocked()
        if schedule_id is not None:
            schedules = [_find_schedule(schedules, schedule_id)]

        result: list[dict[str, Any]] = []
        for schedule in schedules:
            parent_id = schedule.get("id")
            for item in schedule.get("events", []):
                current_type = item.get("type", "event")
                if item_type != "all" and current_type != item_type:
                    continue
                result.append({**item, "schedule_id": parent_id})

        return result


def replace_recurring_events(
    schedule_id: int,
    title: str,
    events: list[dict[str, Any]],
    replace_titles: list[str] | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Атомарно заменяет повторяющиеся серии с указанными названиями."""
    clean_title = str(title or "").strip()
    if not clean_title:
        raise ValueError("Для замены серии укажите название события.")
    titles_to_replace = {clean_title.casefold()}
    for value in replace_titles or []:
        alias = str(value or "").strip()
        if alias:
            titles_to_replace.add(alias.casefold())
    if not isinstance(events, list) or not events:
        raise ValueError("Передайте хотя бы одно событие.")
    if any(not isinstance(item, dict) for item in events):
        raise ValueError("Каждое событие должно быть объектом.")

    with _LOCK:
        schedules = _load_unlocked()
        schedule = _find_schedule(schedules, schedule_id)
        existing = schedule.setdefault("events", [])
        retained = [
            item for item in existing
            if not (
                item.get("type", "event") == "event"
                and str(item.get("title", "")).strip().casefold() in titles_to_replace
                and "повторяется каждую неделю" in str(item.get("description", "")).casefold()
            )
        ]
        replaced_count = len(existing) - len(retained)
        pending: list[dict[str, Any]] = []
        batch_default_color = _next_palette_color(retained)

        for data in events:
            event_title = str(data.get("title", "") or "").strip()
            if not event_title:
                raise ValueError("У каждого события должно быть название.")
            time_range = _validate_time_range(data, required=True)
            assert time_range is not None
            _validate_range_in_schedule(time_range, schedule)
            day_index = _validate_task_day_index(data.get("day_index"), schedule)
            if day_index is None:
                raise ValueError("Для каждого события укажите день расписания.")
            start, end = time_range
            if start // 1440 != day_index or (end - 1) // 1440 != day_index:
                raise ValueError("Время события не соответствует выбранному дню.")

            signature = (event_title.casefold(), day_index, start, end)
            previous_items = [
                item for item in [*retained, *pending]
                if item.get("type", "event") == "event"
            ]
            if any((
                str(item.get("title", "")).strip().casefold(),
                int(item.get("day_index", -1)),
                int(item.get("start_time_in_minutes", -1)),
                int(item.get("end_time_in_minutes", -1)),
            ) == signature for item in previous_items
                   if item.get("day_index") is not None
                   and item.get("start_time_in_minutes") is not None
                   and item.get("end_time_in_minutes") is not None):
                continue

            for previous in previous_items:
                if previous.get("day_index") is None or int(previous["day_index"]) != day_index:
                    continue
                previous_start = previous.get("start_time_in_minutes")
                previous_end = previous.get("end_time_in_minutes")
                if previous_start is None or previous_end is None:
                    continue
                if start < int(previous_end) and int(previous_start) < end:
                    raise ValueError(
                        f"Новое событие «{event_title}» пересекается с "
                        f"«{previous.get('title', 'Без названия')}». Ничего не изменено."
                    )

            pending.append({
                "id": _next_event_id([*retained, *pending]),
                "type": "event",
                "title": event_title,
                "description": str(data.get("description", "") or "").strip(),
                "color": _validate_color(data.get("color"), batch_default_color),
                "day_index": day_index,
                "start_time_in_minutes": start,
                "end_time_in_minutes": end,
            })

        if not pending and replaced_count:
            raise ValueError(
                "Новые интервалы уже заняты другими событиями; прежняя серия не удалена. Ничего не изменено."
            )
        if not pending and not replaced_count:
            return [], 0

        schedule["events"] = [*retained, *pending]
        schedule["events"].sort(
            key=lambda item: (
                item.get("start_time_in_minutes") is None,
                item.get("start_time_in_minutes", 0) or 0,
            )
        )
        _save_unlocked(schedules)
        return [dict(item) for item in pending], replaced_count


def delete_all_events(schedule_id: int) -> int:
    """Удаляет все обычные события выбранного расписания, сохраняя дедлайны."""
    with _LOCK:
        schedules = _load_unlocked()
        schedule = _find_schedule(schedules, schedule_id)
        events = schedule.setdefault("events", [])
        retained = [item for item in events if item.get("type", "event") != "event"]
        deleted_count = len(events) - len(retained)
        if deleted_count:
            schedule["events"] = retained
            _save_unlocked(schedules)
        return deleted_count



def spread_events_apart_by_color(
    schedule_id: int,
    color: str,
    *,
    adjust_time: bool = False,
) -> dict[str, Any]:
    """Разносит только события заданного цвета по максимально удалённым дням.

    Расстояния считаются циклически: воскресенье соседствует с понедельником.
    ID, названия, описания, цвета и длительности сохраняются. Остальные события
    и дедлайны остаются нетронутыми; временные интервалы выбранных событий при
    необходимости подбираются так, чтобы не пересекаться с другими событиями.
    """
    normalized_color = str(color or '').strip().upper()
    normalized_color = LEGACY_COLOR_MAP.get(normalized_color, normalized_color)
    if normalized_color.lower() not in ALLOWED_COLORS:
        raise ValueError('Неизвестный цвет для фильтра оптимизации.')

    from itertools import combinations, permutations

    with _LOCK:
        schedules = _load_unlocked()
        schedule = _find_schedule(schedules, schedule_id)
        period = schedule.get('period', 'Week')
        day_count = {'Day': 1, 'Week': 7, 'Month': 28}.get(period)
        if day_count is None:
            raise ValueError('Неизвестный период расписания.')
        if period != 'Week':
            raise ValueError('Распределение по недельному циклу доступно для недельного расписания.')

        items = schedule.setdefault('events', [])
        selected_positions = [
            index for index, item in enumerate(items)
            if item.get('type', 'event') == 'event'
            and str(item.get('color', '')).strip().upper() == normalized_color
        ]
        selected_count = len(selected_positions)
        color_name = next(
            (entry['name'] for entry in BASE_COLOR_PALETTE if entry['value'].upper() == normalized_color),
            normalized_color,
        )
        if not selected_count:
            return {
                'success': True, 'changed': False, 'moved_count': 0,
                'selected_count': 0, 'selected_color': normalized_color,
                'message': f'В расписании нет событий цвета «{color_name.lower()}». Ничего не изменено.',
                'moves': [],
            }
        if selected_count == 1:
            return {
                'success': True, 'changed': False, 'moved_count': 0,
                'selected_count': 1, 'selected_color': normalized_color,
                'message': f'Есть только одно событие цвета «{color_name.lower()}»; разносить его не требуется.',
                'moves': [],
            }
        if selected_count > day_count:
            raise ValueError(
                f'Нельзя разнести {selected_count} событий цвета «{color_name.lower()}» по {day_count} разным дням.'
            )

        def get_day(item: dict[str, Any]) -> int:
            raw = item.get('day_index')
            if raw is None and item.get('start_time_in_minutes') is not None:
                raw = int(item['start_time_in_minutes']) // 1440
            if raw is None:
                raise ValueError(f'У события «{item.get("title", "Без названия")}» не указан день.')
            day = int(raw)
            if not 0 <= day < day_count:
                raise ValueError(f'У события ID {item.get("id")} некорректный день.')
            return day

        selected = [(position, dict(items[position])) for position in selected_positions]
        selected.sort(key=lambda pair: (get_day(pair[1]), int(pair[1].get('id', 0) or 0)))
        selected_ids = {int(item.get('id')) for _, item in selected}
        others_by_day: dict[int, list[tuple[int, int]]] = {day: [] for day in range(day_count)}
        for position, item in enumerate(items):
            if position in selected_positions or item.get('type', 'event') != 'event':
                continue
            start, end = item.get('start_time_in_minutes'), item.get('end_time_in_minutes')
            if start is None or end is None:
                continue
            day = get_day(item)
            local_start = int(start) % 1440
            duration = int(end) - int(start)
            if duration > 0 and duration <= 1440 and local_start + duration <= 1440:
                others_by_day[day].append((local_start, local_start + duration))

        def choose_start(day: int, item: dict[str, Any]) -> tuple[int | None, int]:
            raw_start = item.get('start_time_in_minutes')
            raw_end = item.get('end_time_in_minutes')
            if raw_start is None and raw_end is None:
                return None, 0
            if raw_start is None or raw_end is None:
                raise ValueError(f'У события «{item.get("title", "Без названия")}» неполный временной интервал.')
            old_local = int(raw_start) % 1440
            duration = int(raw_end) - int(raw_start)
            if duration <= 0 or duration > 1440:
                raise ValueError(f'У события «{item.get("title", "Без названия")}» некорректная длительность.')
            latest = 1440 - duration
            candidates = list(range(0, latest + 1, 15))
            if latest % 15:
                candidates.append(latest)
            busy = others_by_day[day]
            candidates = [
                start for start in candidates
                if all(start >= busy_end or busy_start >= start + duration for busy_start, busy_end in busy)
            ]
            if not candidates:
                return None, -1
            if adjust_time:
                candidates.sort(key=lambda value: (abs(value - 720), abs(value - old_local), value))
            else:
                candidates.sort(key=lambda value: (abs(value - old_local), abs(value - 720), value))
            chosen = candidates[0]
            return chosen, abs(chosen - old_local)

        def spacing_quality(days: tuple[int, ...]) -> tuple[int, int]:
            gaps = [days[index + 1] - days[index] for index in range(len(days) - 1)]
            gaps.append(days[0] + day_count - days[-1])
            minimum_gap = min(gaps)
            variance_cost = sum((gap * selected_count - day_count) ** 2 for gap in gaps)
            return minimum_gap, -variance_cost

        day_combinations = list(combinations(range(day_count), selected_count))
        best_spacing = max(spacing_quality(days) for days in day_combinations)
        day_combinations = [days for days in day_combinations if spacing_quality(days) == best_spacing]

        best_plan: tuple[tuple[int, int, int, tuple[int, ...]], list[dict[str, Any]]] | None = None
        for days in day_combinations:
            for assigned_days in permutations(days):
                planned: list[dict[str, Any]] = []
                moved_count = 0
                total_time_shift = 0
                feasible = True
                for (position, item), target_day in zip(selected, assigned_days):
                    old_day = get_day(item)
                    start_local, shift = choose_start(target_day, item)
                    if shift < 0:
                        feasible = False
                        break
                    updated = dict(item)
                    updated['day_index'] = target_day
                    if start_local is not None:
                        duration = int(item['end_time_in_minutes']) - int(item['start_time_in_minutes'])
                        updated['start_time_in_minutes'] = target_day * 1440 + start_local
                        updated['end_time_in_minutes'] = target_day * 1440 + start_local + duration
                    planned.append({
                        'position': position,
                        'updated': updated,
                        'from_day': old_day,
                        'to_day': target_day,
                        'time_shift': shift,
                    })
                    moved_count += old_day != target_day
                    total_time_shift += shift
                if not feasible:
                    continue
                score = (moved_count, total_time_shift, sum(abs(p['from_day'] - p['to_day']) for p in planned), tuple(assigned_days))
                if best_plan is None or score < best_plan[0]:
                    best_plan = (score, planned)

        if best_plan is None:
            raise ValueError('Не удалось подобрать свободные интервалы для оранжевых событий. Ничего не изменено.')

        moves: list[dict[str, Any]] = []
        for plan in best_plan[1]:
            updated = plan['updated']
            position = plan['position']
            items[position] = updated
            if plan['from_day'] != plan['to_day'] or plan['time_shift']:
                moves.append({
                    'id': updated.get('id'), 'title': updated.get('title', 'Без названия'),
                    'from_day': plan['from_day'], 'to_day': plan['to_day'],
                    'old_start_time_in_minutes': item.get('start_time_in_minutes'),
                    'old_end_time_in_minutes': item.get('end_time_in_minutes'),
                    'start_time_in_minutes': updated.get('start_time_in_minutes'),
                    'end_time_in_minutes': updated.get('end_time_in_minutes'),
                    'color': updated.get('color'), 'time_changed': bool(plan['time_shift']),
                })

        if moves:
            items.sort(key=lambda item: (
                item.get('start_time_in_minutes') is None,
                item.get('start_time_in_minutes', 0) or 0,
                int(item.get('id', 0) or 0),
            ))
            _save_unlocked(schedules)

        final_selected = [item for item in items if item.get('type', 'event') == 'event' and str(item.get('color', '')).upper() == normalized_color]
        final_days = sorted(get_day(item) for item in final_selected)
        gaps = [final_days[index + 1] - final_days[index] for index in range(len(final_days) - 1)]
        if final_days:
            gaps.append(final_days[0] + day_count - final_days[-1])
        return {
            'success': True, 'changed': bool(moves), 'moved_count': len(moves),
            'selected_count': selected_count, 'selected_color': normalized_color,
            'days': final_days, 'circular_gaps': gaps,
            'total_events_in_schedule': sum(1 for item in items if item.get('type', 'event') == 'event'),
            'moves': moves,
            'message': f'Распределил {selected_count} событий цвета «{color_name.lower()}» по максимально удалённым дням. Остальные события и дедлайны не менялись.',
        }

def rebalance_events(
    schedule_id: int,
    *,
    max_events_per_day: int = 1,
    strategy: str = "balanced",
    scope_color: str | None = None,
    adjust_time: bool = False,
) -> dict[str, Any]:
    """Распределяет существующие события по дням без создания или удаления записей.

    Сохраняет ID, название, описание, цвет, длительность и время суток.
    Даты и время дедлайнов (type=task) не затрагиваются.
    """
    if isinstance(max_events_per_day, bool) or not isinstance(max_events_per_day, int):
        raise ValueError("Лимит событий на день должен быть целым числом.")
    if not 1 <= max_events_per_day <= 7:
        raise ValueError("Лимит событий на день должен быть от 1 до 7.")
    if scope_color is not None:
        if strategy != "spread_apart":
            raise ValueError("Для цветового фильтра требуется стратегия spread_apart.")
        return spread_events_apart_by_color(schedule_id, scope_color, adjust_time=adjust_time)
    if strategy not in {"balanced", "fewest_moves"}:
        raise ValueError("Неизвестная стратегия распределения.")

    with _LOCK:
        schedules = _load_unlocked()
        schedule = _find_schedule(schedules, schedule_id)
        period = schedule.get("period", "Week")
        day_count = {"Day": 1, "Week": 7, "Month": 28}.get(period)
        if day_count is None:
            raise ValueError("Неизвестный период расписания.")

        items = schedule.setdefault("events", [])
        event_positions = [
            index for index, item in enumerate(items)
            if item.get("type", "event") == "event"
        ]
        if not event_positions:
            return {
                "success": True, "changed": False, "moved_count": 0,
                "total_events": 0, "max_events_per_day": max_events_per_day,
                "message": "В расписании пока нет событий для распределения.", "moves": [],
            }

        capacity = day_count * max_events_per_day
        if len(event_positions) > capacity:
            raise ValueError(
                f"Невозможно разместить {len(event_positions)} событий: "
                f"в периоде {day_count} дней при лимите {max_events_per_day} "
                f"на день доступно максимум {capacity} мест. Ничего не изменено."
            )

        buckets: dict[int, list[int]] = {day: [] for day in range(day_count)}
        for position in event_positions:
            item = items[position]
            raw_day = item.get("day_index")
            raw_start = item.get("start_time_in_minutes")
            if raw_day is None and raw_start is not None:
                try:
                    raw_day = int(raw_start) // 1440
                except (TypeError, ValueError, OverflowError):
                    raw_day = None
            if raw_day is None:
                raise ValueError(
                    f"У события «{item.get('title', 'Без названия')}» (ID {item.get('id')}) "
                    "не указан день. Ничего не изменено."
                )
            if isinstance(raw_day, bool):
                raise ValueError("В расписании найден некорректный индекс дня. Ничего не изменено.")
            try:
                day = int(raw_day)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("В расписании найден некорректный индекс дня. Ничего не изменено.") from exc
            if day < 0 or day >= day_count:
                raise ValueError(
                    f"У события с ID {item.get('id')} некорректный день {day}. Ничего не изменено."
                )
            buckets[day].append(position)

        # Сначала сохраняем уже корректно размещённые записи; лишние перемещаем.
        overflow: list[int] = []
        for day in range(day_count):
            positions = buckets[day]
            positions.sort(key=lambda pos: (
                items[pos].get("start_time_in_minutes") is None,
                items[pos].get("start_time_in_minutes", 0) or 0,
                int(items[pos].get("id", 0) or 0),
            ))
            overflow.extend(positions[max_events_per_day:])
            buckets[day] = positions[:max_events_per_day]

        moves: list[dict[str, Any]] = []
        for position in overflow:
            occupied_days = [day for day, positions in buckets.items() if positions]
            candidates = [day for day, positions in buckets.items() if len(positions) < max_events_per_day]
            if not candidates:
                raise ValueError("Не удалось найти свободный день. Ничего не изменено.")

            def distance(left: int, right: int) -> int:
                direct = abs(left - right)
                return min(direct, day_count - direct)

            if strategy == "fewest_moves":
                target_day = min(candidates)
            else:
                def score(day: int) -> tuple[int, int, int]:
                    if not occupied_days:
                        return (day_count, day_count * day_count, -day)
                    distances = [distance(day, occupied) for occupied in occupied_days]
                    return (min(distances), sum(distances), -day)
                target_day = max(candidates, key=score)

            item = items[position]
            raw_old_day = item.get("day_index")
            if raw_old_day is None and item.get("start_time_in_minutes") is not None:
                raw_old_day = int(item["start_time_in_minutes"]) // 1440
            old_day = int(raw_old_day)

            raw_start = item.get("start_time_in_minutes")
            raw_end = item.get("end_time_in_minutes")
            updated = dict(item)
            updated["day_index"] = target_day
            if raw_start is not None:
                start = int(raw_start)
                local_start = start % 1440
                updated["start_time_in_minutes"] = target_day * 1440 + local_start
                if raw_end is not None:
                    duration = int(raw_end) - start
                    if duration <= 0 or duration > 1440 or local_start + duration > 1440:
                        raise ValueError(
                            f"У события «{item.get('title', 'Без названия')}» некорректная длительность. "
                            "Ничего не изменено."
                        )
                    updated["end_time_in_minutes"] = target_day * 1440 + local_start + duration
            elif raw_end is not None:
                raise ValueError(
                    f"У события «{item.get('title', 'Без названия')}» указано окончание без начала. "
                    "Ничего не изменено."
                )

            items[position] = updated
            buckets[target_day].append(position)
            moves.append({
                "id": updated.get("id"),
                "title": updated.get("title", "Без названия"),
                "from_day": old_day,
                "to_day": target_day,
                "start_time_in_minutes": updated.get("start_time_in_minutes"),
                "end_time_in_minutes": updated.get("end_time_in_minutes"),
                "color": updated.get("color"),
            })

        if moves:
            items.sort(key=lambda item: (
                item.get("start_time_in_minutes") is None,
                item.get("start_time_in_minutes", 0) or 0,
                int(item.get("id", 0) or 0),
            ))
            _save_unlocked(schedules)

        return {
            "success": True,
            "changed": bool(moves),
            "moved_count": len(moves),
            "total_events": len(event_positions),
            "max_events_per_day": max_events_per_day,
            "period": period,
            "moves": moves,
            "message": (
                f"Переместил {len(moves)} {('событие' if len(moves) == 1 else 'события' if 2 <= len(moves) <= 4 else 'событий')}. "
                f"Теперь в каждом дне не больше {max_events_per_day} "
                f"{('события' if max_events_per_day == 1 else 'событий')}."
                if moves else
                f"Расписание уже соответствует ограничению: не больше {max_events_per_day} "
                f"{('события' if max_events_per_day == 1 else 'событий')} на день."
            ),
        }


def add_event(schedule_id: int, event: dict[str, Any]) -> dict[str, Any]:
    """Добавляет обычное событие; начало и конец необязательны."""
    title = str(event.get("title", "") or "").strip()
    if not title:
        raise ValueError("У события должно быть название.")

    with _LOCK:
        schedules = _load_unlocked()
        schedule = _find_schedule(schedules, schedule_id)
        time_fields = _validate_optional_time_fields(event, schedule)
        day_index = _validate_task_day_index(event.get("day_index"), schedule)

        new_event: dict[str, Any] = {
            "id": _next_event_id(schedule.setdefault("events", [])),
            "type": "event",
            "title": title,
            "description": str(event.get("description", "") or "").strip(),
            "color": _validate_color(event.get("color"), _next_palette_color(schedule.setdefault("events", []))),
        }
        new_event.update(time_fields)
        if day_index is not None:
            new_event["day_index"] = day_index

        schedule["events"].append(new_event)
        schedule["events"].sort(
            key=lambda item: (
                item.get("start_time_in_minutes") is None,
                item.get("start_time_in_minutes", 0) or 0,
            )
        )
        _save_unlocked(schedules)
        return dict(new_event)



def add_events(schedule_id: int, events: list[dict[str, Any]], *, tasks: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
    """Атомарно добавляет пакет событий в выбранное расписание."""
    if not isinstance(events, list) or not events:
        raise ValueError("Передайте хотя бы одно событие.")
    if any(not isinstance(item, dict) for item in events):
        raise ValueError("Каждое событие должно быть объектом.")

    with _LOCK:
        schedules = _load_unlocked()
        schedule = _find_schedule(schedules, schedule_id)
        existing = schedule.setdefault("events", [])
        pending: list[dict[str, Any]] = []
        batch_default_color = _next_palette_color(existing)

        for data in events:
            title = str(data.get("title", "") or "").strip()
            if not title:
                raise ValueError("У каждого события должно быть название.")
            time_range = _validate_time_range(data, required=True)
            assert time_range is not None
            _validate_range_in_schedule(time_range, schedule)
            day_index = _validate_task_day_index(data.get("day_index"), schedule)
            if day_index is None:
                raise ValueError("Для каждого события укажите день расписания.")
            start, end = time_range
            if start // 1440 != day_index or (end - 1) // 1440 != day_index:
                raise ValueError("Время события не соответствует выбранному дню.")

            signature = (title.casefold(), day_index, start, end)
            previous_items = [
                item for item in [*existing, *pending]
                if item.get("type", "event") == "event"
            ]
            if any((
                str(item.get("title", "")).strip().casefold(),
                int(item.get("day_index", -1)),
                int(item.get("start_time_in_minutes", -1)),
                int(item.get("end_time_in_minutes", -1)),
            ) == signature for item in previous_items
                   if item.get("day_index") is not None
                   and item.get("start_time_in_minutes") is not None
                   and item.get("end_time_in_minutes") is not None):
                continue

            for previous in previous_items:
                if previous.get("day_index") is None or int(previous["day_index"]) != day_index:
                    continue
                previous_start = previous.get("start_time_in_minutes")
                previous_end = previous.get("end_time_in_minutes")
                if previous_start is None or previous_end is None:
                    continue
                if start < int(previous_end) and int(previous_start) < end:
                    raise ValueError(
                        f"Событие «{title}» пересекается с «{previous.get('title', 'Без названия')}"
                        "». Ничего не добавлено."
                    )

            new_event = {
                "id": _next_event_id([*existing, *pending]),
                "type": "event",
                "title": title,
                "description": str(data.get("description", "") or "").strip(),
                "color": _validate_color(data.get("color"), batch_default_color),
                "day_index": day_index,
                "start_time_in_minutes": start,
                "end_time_in_minutes": end,
            }
            pending.append(new_event)

        if not pending and not tasks:
            return []
        existing.extend(pending)
        added_tasks = []
        for data in tasks or []:
            task = _build_task(schedule, data)
            existing.append(task)
            added_tasks.append(task)
        existing.sort(
            key=lambda item: (
                item.get("start_time_in_minutes") is None,
                item.get("start_time_in_minutes", 0) or 0,
            )
        )
        _save_unlocked(schedules)
        return [dict(item) for item in [*pending, *added_tasks]]


def update_event(
    schedule_id: int,
    event_index: int,
    changes: dict[str, Any],
) -> dict[str, Any]:
    allowed_fields = {
        "title", "description", "start_time_in_minutes", "end_time_in_minutes",
        "day_index", "color",
    }
    if not changes or set(changes) - allowed_fields:
        raise ValueError("Укажите допустимые поля для изменения события.")

    with _LOCK:
        schedules = _load_unlocked()
        schedule = _find_schedule(schedules, schedule_id)
        events = schedule.setdefault("events", [])
        event_positions = [
            index for index, item in enumerate(events)
            if item.get("type", "event") == "event"
        ]
        if not isinstance(event_index, int) or not 0 <= event_index < len(event_positions):
            raise ValueError("Событие с таким индексом не найдено.")
        storage_index = event_positions[event_index]

        updated = {**events[storage_index], **changes}
        updated["title"] = str(updated.get("title", "") or "").strip()
        updated["description"] = str(updated.get("description", "") or "").strip()
        updated["color"] = _validate_color(updated.get("color"), DEFAULT_EVENT_COLOR)
        if not updated["title"]:
            raise ValueError("У события должно быть название.")

        time_fields = _validate_optional_time_fields(updated, schedule)
        updated.pop("start_time_in_minutes", None)
        updated.pop("end_time_in_minutes", None)
        updated.update(time_fields)
        if "day_index" in changes and changes["day_index"] is None:
            updated.pop("day_index", None)
        else:
            day_index = _validate_task_day_index(updated.get("day_index"), schedule)
            if day_index is None:
                updated.pop("day_index", None)
            else:
                updated["day_index"] = day_index

        updated["type"] = "event"
        start = updated.get("start_time_in_minutes")
        end = updated.get("end_time_in_minutes")
        day = updated.get("day_index")
        if start is not None and end is not None and day is not None:
            for other_index, other in enumerate(events):
                if other_index == storage_index or other.get("type", "event") != "event":
                    continue
                if int(other.get("day_index", -1)) != int(day):
                    continue
                other_start = other.get("start_time_in_minutes")
                other_end = other.get("end_time_in_minutes")
                if other_start is None or other_end is None:
                    continue
                if int(start) < int(other_end) and int(other_start) < int(end):
                    raise ValueError(
                        f"Изменение события «{updated['title']}» создаёт пересечение "
                        f"с «{other.get('title', 'Без названия')}». Ничего не изменено."
                    )
        events[storage_index] = updated
        events.sort(
            key=lambda item: (
                item.get("start_time_in_minutes") is None,
                item.get("start_time_in_minutes", 0) or 0,
            )
        )
        _save_unlocked(schedules)
        return dict(updated)



def move_events_by_id(
    schedule_id: int,
    day_changes: dict[int, int],
    *,
    expected_state: dict[int, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Атомарно переносит события по ID, сохраняя время, длительность и проверяя снимок."""
    if not isinstance(day_changes, dict) or not day_changes:
        raise ValueError("Для переноса укажите ID событий и новые дни.")

    normalized: dict[int, int] = {}
    for raw_id, raw_day in day_changes.items():
        if isinstance(raw_id, bool) or isinstance(raw_day, bool):
            raise ValueError("ID события и индекс дня должны быть целыми числами.")
        try:
            event_id = int(raw_id)
            target_day = int(raw_day)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("ID события и индекс дня должны быть целыми числами.") from exc
        if event_id <= 0:
            raise ValueError("ID события должен быть положительным числом.")
        normalized[event_id] = target_day

    with _LOCK:
        schedules = _load_unlocked()
        schedule = _find_schedule(schedules, schedule_id)
        items = schedule.setdefault("events", [])
        period = schedule.get("period", "Week")
        day_count = {"Day": 1, "Week": 7, "Month": 28}.get(period)
        if day_count is None:
            raise ValueError("Неизвестный период расписания.")

        positions_by_id = {
            int(item.get("id")): index
            for index, item in enumerate(items)
            if item.get("type", "event") == "event" and item.get("id") is not None
        }
        missing = sorted(set(normalized) - set(positions_by_id))
        if missing:
            raise ValueError("Не найдены события с ID: " + ", ".join(map(str, missing)))

        moving_positions = {positions_by_id[event_id] for event_id in normalized}
        if expected_state is None:
            expected_state = {}
        elif not isinstance(expected_state, dict):
            raise ValueError("Ожидаемое состояние событий повреждено.")
        else:
            try:
                expected_ids = {int(value) for value in expected_state}
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("В ожидаемом состоянии указан некорректный ID события.") from exc
            if expected_ids != set(normalized):
                raise ValueError("Для каждого переносимого события требуется исходный снимок.")
        for raw_id, expected in expected_state.items():
            try:
                event_id = int(raw_id)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("В ожидаемом состоянии указан некорректный ID события.") from exc
            if event_id not in positions_by_id or not isinstance(expected, dict):
                raise ValueError("Ожидаемое состояние события больше не соответствует расписанию.")
            current = items[positions_by_id[event_id]]
            raw_current_day = current.get("day_index")
            if raw_current_day is None and current.get("start_time_in_minutes") is not None:
                raw_current_day = int(current["start_time_in_minutes"]) // 1440
            actual = {
                "day_index": int(raw_current_day) if raw_current_day is not None else None,
                "start_time_in_minutes": current.get("start_time_in_minutes"),
                "end_time_in_minutes": current.get("end_time_in_minutes"),
            }
            for field in ("day_index", "start_time_in_minutes", "end_time_in_minutes"):
                if field in expected and actual[field] != expected[field]:
                    raise ValueError(
                        "Расписание изменилось после расчёта плана. Ничего не перенесено; "
                        "обновите расписание и повторите команду."
                    )
        proposed: dict[int, dict[str, Any]] = {}
        for event_id, target_day in normalized.items():
            if not 0 <= target_day < day_count:
                raise ValueError(f"Для события {event_id} указан день вне выбранного расписания.")
            position = positions_by_id[event_id]
            original = items[position]
            raw_day = original.get("day_index")
            raw_start = original.get("start_time_in_minutes")
            if raw_day is None and raw_start is not None:
                raw_day = int(raw_start) // 1440
            if raw_day is None:
                raise ValueError(f"У события {event_id} не указан исходный день.")
            old_day = int(raw_day)
            shift = (target_day - old_day) * 1440
            updated = dict(original)
            updated["day_index"] = target_day
            if raw_start is not None:
                updated["start_time_in_minutes"] = int(raw_start) + shift
            if original.get("end_time_in_minutes") is not None:
                updated["end_time_in_minutes"] = int(original["end_time_in_minutes"]) + shift
            validated_time_fields = _validate_optional_time_fields(updated, schedule)
            updated.update(validated_time_fields)
            time_range = (
                _validate_time_range(updated, required=True)
                if updated.get("start_time_in_minutes") is not None and updated.get("end_time_in_minutes") is not None
                else None
            )
            if time_range is not None:
                _validate_range_in_schedule(time_range, schedule)
                start, end = time_range
                if start // 1440 != target_day or (end - 1) // 1440 != target_day:
                    raise ValueError(f"Перенос события {event_id} создаёт некорректный временной интервал.")
            proposed[position] = updated

        # Проверяем пересечения на новых днях до записи: при ошибке расписание остаётся нетронутым.
        final_items = [proposed.get(index, item) for index, item in enumerate(items)]
        for position in moving_positions:
            moved = final_items[position]
            moved_start = moved.get("start_time_in_minutes")
            moved_end = moved.get("end_time_in_minutes")
            if moved_start is None or moved_end is None:
                continue
            for other_position, other in enumerate(final_items):
                if other_position == position or other.get("type", "event") != "event":
                    continue
                if int(other.get("day_index", -1)) != int(moved.get("day_index", -2)):
                    continue
                other_start = other.get("start_time_in_minutes")
                other_end = other.get("end_time_in_minutes")
                if other_start is None or other_end is None:
                    continue
                if int(moved_start) < int(other_end) and int(other_start) < int(moved_end):
                    raise ValueError(
                        f"Перенос события «{moved.get('title', 'Без названия')}» создаёт пересечение "
                        f"с событием «{other.get('title', 'Без названия')}». Ничего не изменено."
                    )

        for position, updated in proposed.items():
            items[position] = updated
        items.sort(key=lambda item: (
            item.get("start_time_in_minutes") is None,
            item.get("start_time_in_minutes", 0) or 0,
            int(item.get("id", 0) or 0),
        ))
        _save_unlocked(schedules)
        return [dict(proposed[positions_by_id[event_id]]) for event_id in normalized]


def delete_event(schedule_id: int, event_index: int) -> None:
    """Удаляет обычное событие по индексу (для совместимости с прежним API)."""
    with _LOCK:
        schedules = _load_unlocked()
        schedule = _find_schedule(schedules, schedule_id)
        events = schedule.setdefault("events", [])
        event_positions = [
            index for index, item in enumerate(events)
            if item.get("type", "event") == "event"
        ]
        if not isinstance(event_index, int) or not 0 <= event_index < len(event_positions):
            raise ValueError("Событие с таким индексом не найдено.")
        events.pop(event_positions[event_index])
        _save_unlocked(schedules)


# ---------------------------------------------------------------------
# Задачи внутри расписания (type = "task")
# ---------------------------------------------------------------------

def get_all_tasks(schedule_id: int | None = None) -> list[dict[str, Any]]:
    """Возвращает задачи выбранного расписания или из всех расписаний, если ID не задан."""
    with _LOCK:
        schedules = _load_unlocked()
        if schedule_id is not None:
            schedules = [_find_schedule(schedules, schedule_id)]

        tasks: list[dict[str, Any]] = []
        for schedule in schedules:
            for item in schedule.get("events", []):
                if item.get("type") == "task":
                    # schedule_id добавляется только в возвращаемую копию, в JSON он не дублируется.
                    tasks.append({**item, "schedule_id": schedule.get("id")})
        return tasks


def get_task(schedule_id: int, task_id: int) -> dict[str, Any]:
    with _LOCK:
        schedules = _load_unlocked()
        schedule = _find_schedule(schedules, schedule_id)
        return dict(_find_event(schedule, task_id, event_type="task"))


def _validate_deadline(value: Any) -> str | None:
    """Проверяет дедлайн в формате ISO YYYY-MM-DD; пустое значение очищает дату."""
    if value is None or value == "":
        return None
    if not isinstance(value, str):
        raise ValueError("deadline должна быть датой в формате YYYY-MM-DD.")
    try:
        parsed = date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError("deadline должна быть датой в формате YYYY-MM-DD.") from exc
    if parsed.isoformat() != value:
        raise ValueError("deadline должна быть датой в формате YYYY-MM-DD.")
    return value


def _validate_estimated_duration(value: Any) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool) or (isinstance(value, float) and not value.is_integer()):
        raise ValueError("estimated_duration_minutes должна быть целым числом от 1 до 1440.")
    try:
        duration = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("estimated_duration_minutes должна быть целым числом от 1 до 1440.") from exc
    if not 1 <= duration <= 1440:
        raise ValueError("estimated_duration_minutes должна быть целым числом от 1 до 1440.")
    return duration


def _build_task(schedule: dict[str, Any], data: dict[str, Any]) -> dict[str, Any]:
    title = str(data.get("title", "") or "").strip()
    if not title:
        raise ValueError("У задачи должно быть название.")

    priority = data.get("priority", "medium")
    if not isinstance(priority, str) or priority not in VALID_PRIORITIES:
        raise ValueError("Приоритет должен быть low, medium или high.")

    status = data.get("status", "pending")
    if not isinstance(status, str) or status not in VALID_STATUSES:
        raise ValueError("Статус должен быть pending, in_progress или completed.")
    deadline = _validate_deadline(data.get("deadline"))
    estimated_duration = _validate_estimated_duration(data.get("estimated_duration_minutes"))

    time_fields = _validate_optional_time_fields(data, schedule)
    day_index = _validate_task_day_index(data.get("day_index"), schedule)
    events = schedule.setdefault("events", [])
    task: dict[str, Any] = {
        "id": _next_event_id(events),
        "type": "task",
        "title": title,
        "description": str(data.get("description", "") or "").strip(),
        "deadline": deadline,
        "priority": priority,
        "status": status,
        "color": _validate_color(data.get("color"), _next_palette_color(events)),
    }
    if estimated_duration is not None:
        task["estimated_duration_minutes"] = estimated_duration
    task.update(time_fields)
    if day_index is not None:
        task["day_index"] = day_index
    return dict(task)



def create_task(schedule_id: int, data: dict[str, Any]) -> dict[str, Any]:
    return add_tasks(schedule_id, [data])[0]


def add_tasks(schedule_id: int, tasks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not tasks or not all(isinstance(t, dict) for t in tasks):
        raise ValueError("Передайте непустой список задач.")
    with _LOCK:
        schedules = _load_unlocked()
        schedule = _find_schedule(schedules, schedule_id)
        result = []
        for data in tasks:
            task = _build_task(schedule, data)
            schedule.setdefault("events", []).append(task)
            result.append(task)
        _save_unlocked(schedules)
        return result


def update_task(
    schedule_id: int,
    task_id: int,
    changes: dict[str, Any],
) -> dict[str, Any]:
    allowed_fields = {
        "title", "description", "deadline", "priority", "status",
        "start_time_in_minutes", "end_time_in_minutes", "day_index", "estimated_duration_minutes", "color",
    }
    if not changes:
        raise ValueError("Не указаны изменения.")
    if set(changes) - allowed_fields:
        raise ValueError("Переданы недопустимые поля задачи.")

    with _LOCK:
        schedules = _load_unlocked()
        schedule = _find_schedule(schedules, schedule_id)
        task = _find_event(schedule, task_id, event_type="task")
        updated = {**task, **changes}

        if "title" in changes:
            updated["title"] = str(changes["title"] or "").strip()
        if not str(updated.get("title", "")).strip():
            raise ValueError("У задачи должно быть название.")
        if not isinstance(updated.get("priority", "medium"), str) or updated.get("priority", "medium") not in VALID_PRIORITIES:
            raise ValueError("Приоритет должен быть low, medium или high.")
        if not isinstance(updated.get("status", "pending"), str) or updated.get("status", "pending") not in VALID_STATUSES:
            raise ValueError("Статус должен быть pending, in_progress или completed.")
        if "deadline" in changes:
            updated["deadline"] = _validate_deadline(changes["deadline"])
        if "estimated_duration_minutes" in changes:
            duration = _validate_estimated_duration(changes["estimated_duration_minutes"])
            if duration is None:
                updated.pop("estimated_duration_minutes", None)
            else:
                updated["estimated_duration_minutes"] = duration
        if "color" in changes:
            updated["color"] = _validate_color(changes["color"], DEFAULT_DEADLINE_COLOR)

        # Значение null сбрасывает одну границу; оставшаяся граница сохраняется.
        time_fields = _validate_optional_time_fields(updated, schedule)
        updated.pop("start_time_in_minutes", None)
        updated.pop("end_time_in_minutes", None)
        updated.update(time_fields)

        if "day_index" in changes and changes["day_index"] is None:
            updated.pop("day_index", None)
        else:
            day_index = _validate_task_day_index(updated.get("day_index"), schedule)
            if day_index is None:
                updated.pop("day_index", None)
            else:
                updated["day_index"] = day_index

        updated["type"] = "task"
        index = schedule["events"].index(task)
        schedule["events"][index] = updated
        _save_unlocked(schedules)
        return dict(updated)




def delete_task(schedule_id: int, task_id: int) -> None:
    """Удаляет задачу, не затрагивая обычные события расписания."""
    with _LOCK:
        schedules = _load_unlocked()
        schedule = _find_schedule(schedules, schedule_id)
        task = _find_event(schedule, task_id, event_type="task")
        schedule["events"].remove(task)
        _save_unlocked(schedules)


def update_event_colors(schedule_id: int, assignments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Атомарно назначает отдельный цвет каждому выбранному обычному событию."""
    if not isinstance(assignments, list) or not assignments:
        raise ValueError("Не выбраны события для перекрашивания.")

    normalized: list[tuple[int, str]] = []
    seen_ids: set[int] = set()
    seen_colors: set[str] = set()
    for assignment in assignments:
        if not isinstance(assignment, dict):
            raise ValueError("Каждое назначение цвета должно быть объектом с event_id и color.")
        event_id = _normalise_id(assignment.get("event_id"), "ID события")
        color = assignment.get("color")
        if event_id in seen_ids:
            raise ValueError("Список назначений содержит повторяющиеся ID событий.")
        if not _is_valid_color(color):
            raise ValueError("Каждый цвет должен входить в доступную палитру.")
        normalized_color = str(color).upper()
        if normalized_color in seen_colors:
            raise ValueError("Для режима разных цветов каждый выбранный цвет должен быть уникальным.")
        seen_ids.add(event_id)
        seen_colors.add(normalized_color)
        normalized.append((event_id, normalized_color))

    with _LOCK:
        schedules = _load_unlocked()
        schedule = _find_schedule(schedules, schedule_id)
        by_id = {
            int(item.get("id")): item
            for item in schedule.get("events", [])
            if item.get("id") is not None
        }
        selected: list[tuple[dict[str, Any], str]] = []
        for event_id, color in normalized:
            item = by_id.get(event_id)
            if item is None or item.get("type", "event") != "event":
                raise ValueError(f"Обычное событие с ID {event_id} не найдено.")
            selected.append((item, color))

        updated: list[dict[str, Any]] = []
        for item, color in selected:
            item["color"] = color
            updated.append(dict(item))
        _save_unlocked(schedules)
        return updated


def update_events(schedule_id: int, event_ids: list[int], changes: dict[str, Any]) -> list[dict[str, Any]]:
    """Атомарно обновляет набор обычных событий, не затрагивая дедлайны."""
    if not isinstance(event_ids, list) or not event_ids:
        raise ValueError("Не выбраны события для изменения.")
    if not isinstance(changes, dict) or not changes or set(changes) - {"color"}:
        raise ValueError("Для пакетного изменения событий разрешено менять только цвет.")

    normalized_ids: list[int] = []
    for raw_id in event_ids:
        event_id = _normalise_id(raw_id, "ID события")
        if event_id in normalized_ids:
            raise ValueError("Список событий содержит повторяющиеся ID.")
        normalized_ids.append(event_id)

    new_color = _validate_color(changes.get("color"), DEFAULT_EVENT_COLOR)
    with _LOCK:
        schedules = _load_unlocked()
        schedule = _find_schedule(schedules, schedule_id)
        by_id = {int(item.get("id")): item for item in schedule.get("events", []) if item.get("id") is not None}
        selected: list[dict[str, Any]] = []
        for event_id in normalized_ids:
            item = by_id.get(event_id)
            if item is None or item.get("type", "event") != "event":
                raise ValueError(f"Обычное событие с ID {event_id} не найдено.")
            selected.append(item)

        updated: list[dict[str, Any]] = []
        for item in selected:
            item["color"] = new_color
            updated.append(dict(item))
        _save_unlocked(schedules)
        return updated


def update_item(schedule_id: int, item_id: int, changes: dict[str, Any]) -> dict[str, Any]:
    """Обновляет задачу или обычное событие по ID, не смешивая индексы типов."""
    if not isinstance(changes, dict) or not changes:
        raise ValueError("Не указаны изменения.")

    with _LOCK:
        schedules = _load_unlocked()
        schedule = _find_schedule(schedules, schedule_id)
        item = _find_event(schedule, item_id)
        item_type = item.get("type", "event")

        if item_type == "task":
            return update_task(schedule_id, item_id, changes)

        event_positions = [
            index for index, candidate in enumerate(schedule.get("events", []))
            if candidate.get("type", "event") == "event"
        ]
        event_index = next(
            (position for position, storage_index in enumerate(event_positions)
             if schedule["events"][storage_index] is item),
            None,
        )
        if event_index is None:
            raise ValueError(f"Событие с ID {item_id} не найдено в этом расписании.")
        return update_event(schedule_id, event_index, changes)


def delete_event_by_id(schedule_id: int, event_id: int) -> None:
    with _LOCK:
        schedules = _load_unlocked()
        schedule = _find_schedule(schedules, schedule_id)
        item = _find_event(schedule, event_id, event_type="event")
        schedule["events"].remove(item)
        _save_unlocked(schedules)


def delete_item(schedule_id: int, item_id: int) -> None:
    """Удаляет задачу или событие по его ID."""
    with _LOCK:
        schedules = _load_unlocked()
        schedule = _find_schedule(schedules, schedule_id)
        item = _find_event(schedule, item_id)
        if item.get("type", "event") == "task":
            delete_task(schedule_id, item_id)
            return

        event_positions = [
            index for index, candidate in enumerate(schedule.get("events", []))
            if candidate.get("type", "event") == "event"
        ]
        event_index = next(
            (position for position, storage_index in enumerate(event_positions)
             if schedule["events"][storage_index] is item),
            None,
        )
        if event_index is None:
            raise ValueError(f"Событие с ID {item_id} не найдено в этом расписании.")
        delete_event(schedule_id, event_index)


def _preview_calendar_operations(schedule, operations):
    """Prepare a private working copy. No database or memory write here."""
    from copy import deepcopy
    from Application.Agents.common.operation_plan import CalendarOperation
    if not 1 <= len(operations) <= 16:
        raise ValueError("Допустимо от 1 до 16 операций в одном запросе.")
    staged = deepcopy(schedule)
    items = staged.setdefault("events", [])
    next_id = max((x["id"] for x in items), default=0) + 1
    receipts = []
    for raw in operations:
        op = CalendarOperation.model_validate(raw)
        obj = None
        values = deepcopy(op.values)
        if op.action != "create":
            obj = _find_event(staged, op.item_id, event_type=op.item_type)
        if op.action == "delete":
            items.remove(obj)
            receipts.append({"action":"delete","item":deepcopy(obj)})
            continue
        if op.action == "update":
            merged = {**obj, **values}
        else:
            merged = values
        # Reuse the existing canonical validators. Reapply identity only after
        # validating; a new ID cannot collide with a deleted ID within this plan.
        if op.item_type == "task":
            updated = _build_task(staged, merged)
        else:
            title = str(merged.get("title") or "").strip()
            if not title:
                raise ValueError("У события должно быть название.")
            updated = {"type":"event","title":title,
                       "description":str(merged.get("description") or "").strip(),
                       "color":_validate_color(merged.get("color"), _next_palette_color(items))}
            updated.update(_validate_optional_time_fields(merged, staged))
            day = _validate_task_day_index(merged.get("day_index"), staged)
            if day is not None: updated["day_index"] = day
            start,end=updated.get("start_time_in_minutes"),updated.get("end_time_in_minutes")
            if start is not None and end is not None:
                _validate_range_in_schedule((start,end),staged)
                if day is not None and (start//1440 != day or (end-1)//1440 != day):
                    raise ValueError("Интервал не соответствует выбранному дню.")
        if op.action == "update":
            # Keep metadata not included in the edit schema (e.g. recurrence).
            original = deepcopy(obj)
            for key in ("day_index","start_time_in_minutes","end_time_in_minutes","estimated_duration_minutes"):
                if key in values and key not in updated:
                    original.pop(key, None)
            updated = {**original, **updated, "id":obj["id"]}
            items[items.index(obj)] = updated
        else:
            updated["id"]=next_id
            next_id+=1
            items.append(updated)
        receipts.append({"action":op.action,"item":deepcopy(updated)})
    items.sort(key=lambda x:(x.get("start_time_in_minutes") is None,x.get("start_time_in_minutes",0) or 0))
    return staged,receipts


def preview_calendar_operations(schedule_id: int, expected_events: list[dict], operations: list[dict]):
    with _LOCK:
        schedule = _find_schedule(_load_unlocked(), schedule_id)
        if schedule.get("events", []) != expected_events:
            raise ValueError("Расписание изменилось. Повторите запрос на актуальных данных.")
        return _preview_calendar_operations(schedule, operations)


def commit_calendar_operations(schedule_id: int, expected_events: list[dict], operations: list[dict]):
    """Single atomic file replacement, optimistic snapshot check, final validation."""
    from Application.Agents.common.operation_plan import validate_new_overlaps
    with _LOCK:
        schedules=_load_unlocked()
        current=_find_schedule(schedules,schedule_id)
        if current.get("events",[]) != expected_events:
            raise ValueError("Расписание изменилось. Повторите запрос на актуальных данных.")
        staged,receipts=_preview_calendar_operations(current,operations)
        validate_new_overlaps(expected_events,staged["events"])
        schedules[schedules.index(current)] = staged
        # Existing JSON persistence uses a temporary file + atomic replace.
        _save_unlocked(schedules)
        return receipts
