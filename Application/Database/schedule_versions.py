from __future__ import annotations

import copy
import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from Application.Database import database


DATABASE_DIR = Path(__file__).resolve().parent
VERSIONS_FILE = DATABASE_DIR / "schedule_versions.json"
_LOCK = threading.RLock()


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _empty_store() -> dict[str, Any]:
    return {"schema_version": 1, "schedules": {}}


def _load_unlocked() -> dict[str, Any]:
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)
    if not VERSIONS_FILE.exists():
        return _empty_store()
    try:
        data = json.loads(VERSIONS_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError("Файл schedule_versions.json содержит некорректный JSON.") from exc
    if not isinstance(data, dict) or not isinstance(data.get("schedules", {}), dict):
        raise RuntimeError("Некорректная структура schedule_versions.json.")
    data.setdefault("schema_version", 1)
    data.setdefault("schedules", {})
    return data


def _save_unlocked(data: dict[str, Any]) -> None:
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)
    temporary = VERSIONS_FILE.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(VERSIONS_FILE)


def _entry(store: dict[str, Any], schedule_id: int) -> dict[str, Any]:
    key = str(int(schedule_id))
    entry = store["schedules"].setdefault(
        key,
        {"active_version_id": None, "next_version_id": 1, "versions": []},
    )
    entry.setdefault("active_version_id", None)
    entry.setdefault("next_version_id", 1)
    entry.setdefault("versions", [])
    return entry


def _append_version(
    entry: dict[str, Any],
    events: list[dict[str, Any]],
    *,
    label: str,
    source: str,
    reason: str,
    parent_version_id: int | None,
    restored_from_version_id: int | None = None,
) -> dict[str, Any]:
    version_id = int(entry.get("next_version_id", 1))
    version = {
        "id": version_id,
        "created_at": _now(),
        "label": str(label)[:120],
        "source": source,
        "reason": str(reason)[:240],
        "parent_version_id": parent_version_id,
        "restored_from_version_id": restored_from_version_id,
        "events": copy.deepcopy(events),
    }
    entry["versions"].append(version)
    entry["next_version_id"] = version_id + 1
    entry["active_version_id"] = version_id
    return version


def record_change(
    schedule_id: int,
    before_events: list[dict[str, Any]],
    after_events: list[dict[str, Any]],
    *,
    reason: str,
    source: str = "user_request",
) -> dict[str, Any] | None:
    """Сохраняет оба состояния операции и возвращает ID для возврата к состоянию до неё."""
    if not isinstance(before_events, list) or not isinstance(after_events, list):
        raise ValueError("Снимки расписания должны быть списками событий.")
    if before_events == after_events:
        return None

    with _LOCK:
        store = _load_unlocked()
        entry = _entry(store, schedule_id)
        versions = entry["versions"]
        active_id = entry.get("active_version_id")
        active = next((v for v in versions if v.get("id") == active_id), None)
        before_id: int | None = None

        if not versions:
            baseline = _append_version(
                entry,
                before_events,
                label="Начальное состояние",
                source="baseline",
                reason="Состояние до первого зафиксированного изменения.",
                parent_version_id=None,
            )
            before_id = int(baseline["id"])
        elif active and active.get("events") == before_events:
            before_id = int(active["id"])
        else:
            baseline = _append_version(
                entry,
                before_events,
                label="Состояние до изменения",
                source="checkpoint",
                reason="Снимок текущего расписания перед новой операцией.",
                parent_version_id=int(active_id) if active_id is not None else None,
            )
            before_id = int(baseline["id"])

        after = _append_version(
            entry,
            after_events,
            label=f"После: {reason}" if reason else "После изменения",
            source=source,
            reason=reason,
            parent_version_id=before_id,
        )
        _save_unlocked(store)
        return {
            "before_version_id": before_id,
            "after_version_id": int(after["id"]),
            "active_version_id": int(after["id"]),
        }


def get_active_context(schedule_id: int) -> dict[str, Any]:
    """Короткий доверенный контекст версии для следующего вызова оркестратора."""
    with _LOCK:
        store = _load_unlocked()
        entry = store["schedules"].get(str(int(schedule_id)))
        if not entry or not entry.get("versions"):
            return {
                "active_version_id": None,
                "restored_from_version_id": None,
                "note": "История версий для расписания ещё не создана.",
            }
        versions = entry["versions"]
        by_id = {int(item["id"]): item for item in versions if item.get("id") is not None}
        active_id = entry.get("active_version_id")
        active = by_id.get(int(active_id)) if active_id is not None else None
        if not active:
            return {"active_version_id": None, "note": "Активная версия не определена."}

        restored_from = active.get("restored_from_version_id")
        cursor = active
        visited: set[int] = set()
        while restored_from is None and cursor.get("parent_version_id") is not None:
            parent_id = int(cursor["parent_version_id"])
            if parent_id in visited:
                break
            visited.add(parent_id)
            cursor = by_id.get(parent_id) or {}
            if not cursor:
                break
            restored_from = cursor.get("restored_from_version_id")

        restore_note = ""
        if restored_from is not None:
            restore_note = (
                f"Текущая ветка основана на возврате к версии №{restored_from}; "
                "последующие изменения выполнялись уже поверх восстановленного расписания. "
            )
        return {
            "active_version_id": active_id,
            "source": active.get("source"),
            "restored_from_version_id": restored_from,
            "reason": active.get("reason"),
            "created_at": active.get("created_at"),
            "note": (
                f"Активна версия расписания №{active_id}. "
                + restore_note
                + "Ориентируйся на переданный текущий список событий; отменённые изменения не считай действующими."
            ),
        }


def list_versions(schedule_id: int) -> list[dict[str, Any]]:
    with _LOCK:
        store = _load_unlocked()
        entry = store["schedules"].get(str(int(schedule_id)), {})
        versions = entry.get("versions", []) if isinstance(entry, dict) else []
        return [
            {
                "id": item.get("id"),
                "created_at": item.get("created_at"),
                "label": item.get("label"),
                "source": item.get("source"),
                "reason": item.get("reason"),
                "parent_version_id": item.get("parent_version_id"),
                "restored_from_version_id": item.get("restored_from_version_id"),
                "active": item.get("id") == entry.get("active_version_id"),
                "item_count": len(item.get("events", [])),
            }
            for item in reversed(versions)
        ]


def restore_version(schedule_id: int, version_id: int) -> dict[str, Any]:
    """Восстанавливает выбранный снимок и сохраняет сам возврат как новую версию."""
    with _LOCK:
        store = _load_unlocked()
        entry = store["schedules"].get(str(int(schedule_id)))
        if not entry:
            raise ValueError("Для этого расписания ещё нет сохранённых версий.")
        target = next((v for v in entry.get("versions", []) if int(v.get("id", -1)) == int(version_id)), None)
        if not target:
            raise ValueError("Запрошенная версия расписания не найдена.")
        target_events = copy.deepcopy(target.get("events", []))

    current = database.get_schedule(schedule_id)
    before_events = copy.deepcopy(current.get("events", []))
    if before_events == target_events:
        with _LOCK:
            store = _load_unlocked()
            entry = _entry(store, schedule_id)
            entry["active_version_id"] = int(version_id)
            _save_unlocked(store)
        return {
            "restored_version_id": int(version_id),
            "active_version_id": int(version_id),
            "events": target_events,
            "changed": False,
        }

    database.restore_schedule_events(schedule_id, target_events, before_events)
    change = record_change(
        schedule_id,
        before_events,
        target_events,
        reason=f"Возврат к версии №{version_id}",
        source="rollback",
    )
    if change is None:
        raise RuntimeError("Не удалось записать новую версию после возврата.")

    with _LOCK:
        store = _load_unlocked()
        entry = _entry(store, schedule_id)
        active = next(
            (v for v in entry["versions"] if v.get("id") == change["after_version_id"]),
            None,
        )
        if active is not None:
            active["restored_from_version_id"] = int(version_id)
            active["label"] = f"Возврат к версии №{version_id}"
            _save_unlocked(store)

    return {
        "restored_version_id": int(version_id),
        "active_version_id": int(change["after_version_id"]),
        "events": target_events,
        "changed": True,
    }


def delete_schedule_history(schedule_id: int) -> None:
    with _LOCK:
        store = _load_unlocked()
        if store["schedules"].pop(str(int(schedule_id)), None) is not None:
            _save_unlocked(store)
