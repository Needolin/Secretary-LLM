from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from Application.Database.database import DATABASE_DIR


DEFAULT_SCOPE = "local-user"
MEMORY_DB_FILE = Path(os.getenv("SECRETARY_MEMORY_DB", str(DATABASE_DIR / "agent_memory.sqlite3")))
_LOCK = threading.RLock()
_STOP_WORDS = {
    "это", "этот", "эта", "эти", "там", "тут", "как", "что", "чтобы", "мне", "меня",
    "мой", "моя", "мои", "мое", "моё", "твой", "твоя", "твои", "его", "ее", "её",
    "для", "при", "надо", "нужно", "можно", "давай", "сделай", "составь", "добавь",
    "создай", "покажи", "расписание", "событие", "события", "каждый", "каждую", "день",
    "неделю", "недели", "будни", "выходные", "в", "на", "по", "до", "от", "с", "и",
    "или", "а", "но", "я", "ты", "у", "из", "за", "к", "после", "перед", "около",
}


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _scope() -> str:
    value = os.getenv("SECRETARY_MEMORY_SCOPE", DEFAULT_SCOPE).strip()
    return value[:120] or DEFAULT_SCOPE


def _connect() -> sqlite3.Connection:
    MEMORY_DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(MEMORY_DB_FILE, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    return conn


@contextmanager
def _session():
    """Открывает короткую транзакцию и гарантированно закрывает SQLite-соединение."""
    conn = _connect()
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS memory_chat_summaries (
            scope TEXT NOT NULL,
            chat_id INTEGER NOT NULL,
            summary TEXT NOT NULL DEFAULT '',
            updated_at TEXT NOT NULL,
            PRIMARY KEY(scope, chat_id)
        );
        CREATE TABLE IF NOT EXISTS memory_preferences (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scope TEXT NOT NULL,
            kind TEXT NOT NULL,
            value TEXT NOT NULL,
            keywords TEXT NOT NULL DEFAULT '',
            source_chat_id INTEGER,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            UNIQUE(scope, kind, value)
        );
        CREATE INDEX IF NOT EXISTS idx_memory_preferences_scope
            ON memory_preferences(scope, updated_at DESC);
        CREATE TABLE IF NOT EXISTS memory_episodes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            scope TEXT NOT NULL,
            chat_id INTEGER NOT NULL,
            schedule_id INTEGER,
            user_text TEXT NOT NULL,
            assistant_text TEXT NOT NULL,
            intent_json TEXT NOT NULL DEFAULT '{}',
            status TEXT NOT NULL DEFAULT 'unknown',
            changed_count INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_memory_episodes_scope_time
            ON memory_episodes(scope, created_at DESC);
        CREATE INDEX IF NOT EXISTS idx_memory_episodes_chat_time
            ON memory_episodes(chat_id, created_at DESC);
        CREATE TABLE IF NOT EXISTS working_memory (
            scope TEXT NOT NULL,
            chat_id INTEGER NOT NULL,
            state_json TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY(scope, chat_id)
        );
        """
    )


def _safe_object_json(value: Any) -> dict[str, Any]:
    try:
        parsed = json.loads(value or "{}") if isinstance(value, str) else value
    except (TypeError, json.JSONDecodeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _tokens(text: str) -> set[str]:
    words = re.findall(r"[a-zа-яё0-9]{3,}", str(text or "").casefold().replace("ё", "е"))
    return {word for word in words if word not in _STOP_WORDS}


def _extract_preference(text: str) -> tuple[str, str] | None:
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(clean) < 12 or len(clean) > 500:
        return None
    lowered = clean.casefold().replace("ё", "е")
    if re.search(
        r"\b(?:не ставь|не планируй|не добавляй|не добавлять|не стоит добавлять|"
        r"не надо добавлять|не нужно добавлять|не используй|не использовать|"
        r"избегай|никогда не|всегда ставь|всегда планируй|обойтись без|не нужен)\b",
        lowered,
    ) or re.search(r"\bбез\s+(?:отдельного|нового|новых)\s+(?:агент|оптимайзер)", lowered):
        return "constraint", clean
    if re.search(
        r"\b(?:предпочитаю|мне удобнее|мне удобно|мне подходит|обычно я|запомни|важно,? чтобы)\b",
        lowered,
    ):
        return "preference", clean
    return None


def save_working_state(chat_id: int, state: dict[str, Any]) -> None:
    if isinstance(chat_id, bool) or int(chat_id) <= 0:
        raise ValueError("chat_id должен быть положительным целым числом.")
    payload = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    with _LOCK, _session() as conn:
        _ensure_schema(conn)
        conn.execute(
            """INSERT INTO working_memory(scope, chat_id, state_json, updated_at)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(scope, chat_id) DO UPDATE SET
                 state_json=excluded.state_json, updated_at=excluded.updated_at""",
            (_scope(), int(chat_id), payload, _now()),
        )


def clear_working_state(chat_id: int) -> None:
    with _LOCK, _session() as conn:
        _ensure_schema(conn)
        conn.execute(
            "DELETE FROM working_memory WHERE scope=? AND chat_id=?",
            (_scope(), int(chat_id)),
        )


def get_working_state(chat_id: int) -> dict[str, Any] | None:
    with _LOCK, _session() as conn:
        _ensure_schema(conn)
        row = conn.execute(
            "SELECT state_json FROM working_memory WHERE scope=? AND chat_id=?",
            (_scope(), int(chat_id)),
        ).fetchone()
    if not row:
        return None
    try:
        value = json.loads(row["state_json"])
    except (TypeError, json.JSONDecodeError):
        clear_working_state(chat_id)
        return None
    return value if isinstance(value, dict) else None


def _score(query_tokens: set[str], text: str) -> int:
    if not query_tokens:
        return 0
    candidate = _tokens(text)
    score = 0
    for token in query_tokens:
        if token in candidate:
            score += 3
            continue
        for item in candidate:
            prefix_length = min(len(token), len(item)) - 2
            if prefix_length >= 4 and token[:prefix_length] == item[:prefix_length]:
                score += 1
                break
    return score


def build_context(
    chat_id: int,
    schedule_id: int | None,
    query: str,
    *,
    recent_episodes: int = 10,
    relevant_limit: int = 8,
) -> dict[str, Any]:
    """Loads STM summary, explicit LTM facts, relevant episodes and current working state."""
    scope = _scope()
    query_tokens = _tokens(query)
    with _LOCK, _session() as conn:
        _ensure_schema(conn)
        profile = conn.execute(
            "SELECT summary FROM memory_chat_summaries WHERE scope=? AND chat_id=?",
            (scope, int(chat_id)),
        ).fetchone()
        working = conn.execute(
            "SELECT state_json FROM working_memory WHERE scope=? AND chat_id=?",
            (scope, int(chat_id)),
        ).fetchone()
        preferences = conn.execute(
            "SELECT id, kind, value, keywords, updated_at FROM memory_preferences "
            "WHERE scope=? ORDER BY updated_at DESC", (scope,)
        ).fetchall()
        recent = conn.execute(
            """SELECT id, user_text, assistant_text, intent_json, status, schedule_id, changed_count, created_at
               FROM memory_episodes WHERE scope=? AND chat_id=?
               ORDER BY id DESC LIMIT ?""",
            (scope, int(chat_id), int(recent_episodes)),
        ).fetchall()
        # Keep a rolling cross-chat window, but never let it evict older episodes
        # from this conversation or the currently selected schedule. Those are
        # the two strongest anchors for resolving references and follow-ups.
        relevant_scope_episodes = conn.execute(
            """SELECT id, user_text, assistant_text, intent_json, status, schedule_id, changed_count, chat_id, created_at
               FROM memory_episodes
               WHERE scope=? AND (chat_id=? OR (? IS NOT NULL AND schedule_id=?))
               ORDER BY id DESC""",
            (scope, int(chat_id), schedule_id, schedule_id),
        ).fetchall()
        global_episodes = conn.execute(
            """SELECT id, user_text, assistant_text, intent_json, status, schedule_id, changed_count, chat_id, created_at
               FROM memory_episodes WHERE scope=?
               ORDER BY id DESC LIMIT 160""",
            (scope,),
        ).fetchall()

    working_state = None
    if working:
        try:
            candidate = json.loads(working["state_json"])
            working_state = candidate if isinstance(candidate, dict) else None
        except json.JSONDecodeError:
            working_state = None

    facts: list[dict[str, Any]] = []
    for row in preferences:
        score = _score(query_tokens, row["value"] + " " + row["keywords"])
        facts.append({"kind": row["kind"], "value": row["value"], "score": score})
    # Relevance outranks category: an unrelated old constraint must not crowd
    # out a directly relevant preference. Constraints win only on equal scores.
    facts.sort(key=lambda item: (item["score"], item["kind"] == "constraint"), reverse=True)

    scored_episodes: list[dict[str, Any]] = []
    seen_ids: set[int] = set()
    merged_episodes = {int(row["id"]): row for row in global_episodes}
    merged_episodes.update({int(row["id"]): row for row in relevant_scope_episodes})
    for row in merged_episodes.values():
        body = f"{row['user_text']} {row['assistant_text']} {row['intent_json']}"
        score = _score(query_tokens, body)
        same_chat = int(row["chat_id"]) == int(chat_id)
        same_schedule = schedule_id is not None and row["schedule_id"] == schedule_id
        if score > 0 or same_chat or same_schedule:
            parsed_intent = _safe_object_json(row["intent_json"])
            item = {
                "id": int(row["id"]),
                "user": row["user_text"],
                "result": row["assistant_text"],
                "status": row["status"],
                "intent": parsed_intent if isinstance(parsed_intent, dict) else {},
                "changed_count": int(row["changed_count"] or 0),
                "schedule_id": row["schedule_id"],
                "chat_id": int(row["chat_id"]),
                "created_at": row["created_at"],
                "score": score + (3 if same_chat else 0) + (2 if same_schedule else 0),
            }
            scored_episodes.append(item)
            seen_ids.add(item["id"])
    scored_episodes.sort(key=lambda item: (item["score"], item["id"]), reverse=True)

    # Preserve the latest mutation of the selected schedule independently of
    # lexical ranking and the global rolling window. This supports references
    # from a new chat even after many unrelated interactions.
    mutation_intents = {
        "atomic_plan",
        "create_task", "update_task", "delete_task", "create_event",
        "create_multiple_events", "move_event", "delete_event",
        "delete_all_events", "rebalance_schedule", "update_event",
        "replace_recurring_events",
    }
    latest_schedule_mutation = None
    for row in sorted(relevant_scope_episodes, key=lambda item: int(item["id"]), reverse=True):
        if schedule_id is not None and row["schedule_id"] != schedule_id:
            continue
        parsed_intent = _safe_object_json(row["intent_json"])
        if str(parsed_intent.get("intent", "")) not in mutation_intents:
            continue
        latest_schedule_mutation = {
            "id": int(row["id"]),
            "user": row["user_text"],
            "result": row["assistant_text"],
            "status": row["status"],
            "intent": parsed_intent,
            "changed_count": int(row["changed_count"] or 0),
            "schedule_id": row["schedule_id"],
            "chat_id": int(row["chat_id"]),
            "created_at": row["created_at"],
            "score": 0,
        }
        break

    return {
        "scope": scope,
        "schedule_id": schedule_id,
        "chat_summary": str(profile["summary"] if profile else "")[:2400],
        "working_state": working_state,
        "preferences": facts[:8],
        "recent_episodes": [
            {
                "id": int(row["id"]),
                "user": row["user_text"],
                "result": row["assistant_text"],
                "status": row["status"],
                "intent": _safe_object_json(row["intent_json"]),
                "changed_count": int(row["changed_count"] or 0),
                "schedule_id": row["schedule_id"],
                "created_at": row["created_at"],
            }
            for row in recent
        ],
        "relevant_episodes": scored_episodes[:relevant_limit],
        "latest_schedule_mutation": latest_schedule_mutation,
    }


def record_interaction(
    *,
    chat_id: int,
    schedule_id: int | None,
    user_text: str,
    assistant_text: str,
    intent: dict[str, Any] | None,
    status: str,
    changed_count: int = 0,
) -> None:
    """Stores an episode, refreshes a compact summary and extracts explicit preferences."""
    scope = _scope()
    timestamp = _now()
    user_text = str(user_text or "").strip()[:2000]
    assistant_text = str(assistant_text or "").strip()[:2000]
    intent_data = json.dumps(intent or {}, ensure_ascii=False, separators=(",", ":"))
    preference = _extract_preference(user_text)

    with _LOCK, _session() as conn:
        _ensure_schema(conn)
        conn.execute(
            """INSERT INTO memory_episodes(
                scope, chat_id, schedule_id, user_text, assistant_text,
                intent_json, status, changed_count, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (scope, int(chat_id), schedule_id, user_text, assistant_text,
             intent_data, str(status or "unknown"), int(changed_count), timestamp),
        )
        if preference:
            kind, value = preference
            keywords = " ".join(sorted(_tokens(value)))
            conn.execute(
                """INSERT INTO memory_preferences(
                    scope, kind, value, keywords, source_chat_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(scope, kind, value) DO UPDATE SET updated_at=excluded.updated_at""",
                (scope, kind, value, keywords, int(chat_id), timestamp, timestamp),
            )
        recent = conn.execute(
            """SELECT user_text, assistant_text, status FROM memory_episodes
               WHERE scope=? AND chat_id=? ORDER BY id DESC LIMIT 10""",
            (scope, int(chat_id)),
        ).fetchall()
        summary_lines = []
        for row in reversed(recent):
            result = re.sub(r"\s+", " ", row["assistant_text"]).strip()
            if len(result) > 180:
                result = result[:177] + "…"
            query = re.sub(r"\s+", " ", row["user_text"]).strip()
            if len(query) > 180:
                query = query[:177] + "…"
            summary_lines.append(f"Пользователь: {query} Результат: {result} [{row['status']}]")
        summary = "\n".join(summary_lines)[-2400:]
        conn.execute(
            """INSERT INTO memory_chat_summaries(scope, chat_id, summary, updated_at)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(scope, chat_id) DO UPDATE SET
                 summary=excluded.summary, updated_at=excluded.updated_at""",
            (scope, int(chat_id), summary, timestamp),
        )


def delete_chat_memory(chat_id: int) -> None:
    """Removes only chat-scoped working state and episodes; global preferences remain."""
    with _LOCK, _session() as conn:
        _ensure_schema(conn)
        conn.execute("DELETE FROM working_memory WHERE scope=? AND chat_id=?", (_scope(), int(chat_id)))
        conn.execute("DELETE FROM memory_episodes WHERE scope=? AND chat_id=?", (_scope(), int(chat_id)))
        conn.execute("DELETE FROM memory_chat_summaries WHERE scope=? AND chat_id=?", (_scope(), int(chat_id)))
