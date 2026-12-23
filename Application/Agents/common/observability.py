"""Structured, privacy-aware execution traces for local agent debugging.

The trace records observable decisions, validated tool calls, results and errors.
It deliberately does not capture hidden chain-of-thought or API credentials.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import os
import re
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_TRACE_CONTEXT: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    "secretary_agent_trace", default=None
)
_LOCK = threading.RLock()
_SECRET_WORDS = ("api_key", "api-key", "apikey", "secret", "password", "authorization", "access_token", "refresh_token", "token")
_SECRET_TEXT_PATTERNS = (
    re.compile(r"(?i)(api[_ -]?key|client[_ -]?secret|access[_ -]?token|refresh[_ -]?token|password|authorization)\s*[:=]\s*([^\s,;]+)"),
    re.compile(r"(?i)(bearer)\s+([A-Za-z0-9._~+/-]+=*)"),
)
_SECRET_ENV_NAMES = (
    "CLOUD_API_KEY", "OPENAI_API_KEY", "API_KEY", "CLOUD_API_SECRET",
    "OPENAI_API_SECRET", "CLIENT_SECRET", "ACCESS_TOKEN", "REFRESH_TOKEN",
)

def _known_secret_values() -> list[str]:
    values = {os.getenv(name, "").strip() for name in _SECRET_ENV_NAMES}
    return sorted((value for value in values if len(value) >= 6), key=len, reverse=True)


def _enabled() -> bool:
    value = os.getenv("SECRETARY_AGENT_TRACE", "1").strip().casefold()
    return value not in {"0", "false", "no", "off"}


def _trace_path() -> Path:
    configured = os.getenv("SECRETARY_TRACE_FILE", "").strip()
    if configured:
        path = Path(configured).expanduser()
        return path if path.is_absolute() else (_PROJECT_ROOT / path)
    return _PROJECT_ROOT / "logs" / "agent_trace.jsonl"


def _clean(value: Any, *, key: str = "", depth: int = 0) -> Any:
    if any(secret in key.casefold() for secret in _SECRET_WORDS):
        return "[REDACTED]"
    if depth > 7:
        return "[MAX_DEPTH]"
    if isinstance(value, dict):
        return {str(k): _clean(v, key=str(k), depth=depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(item, depth=depth + 1) for item in value[:100]]
    if isinstance(value, str):
        safe_text = value
        for secret_value in _known_secret_values():
            safe_text = safe_text.replace(secret_value, "[REDACTED_SECRET]")
        for pattern in _SECRET_TEXT_PATTERNS:
            safe_text = pattern.sub(lambda match: f"{match.group(1)}=[REDACTED]" if "=" in match.group(0) or ":" in match.group(0) else f"{match.group(1)} [REDACTED]", safe_text)
        return safe_text if len(safe_text) <= 4000 else safe_text[:4000] + "...[TRUNCATED]"
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)


def current_trace_id() -> str | None:
    context = _TRACE_CONTEXT.get()
    return str(context["trace_id"]) if context and context.get("trace_id") else None


def trace_event(event: str, **details: Any) -> None:
    """Append one structured record to the active local trace, if enabled."""
    if not _enabled():
        return
    context = _TRACE_CONTEXT.get()
    if context is None:
        return
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "trace_id": context["trace_id"],
        "event": str(event),
        **_clean(details),
    }
    path = _trace_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False, default=str, separators=(",", ":"))
        with _LOCK, path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
            stream.flush()
    except OSError:
        # Diagnostics must never break the user's scheduling operation.
        return


@contextmanager
def trace_scope(
    *, command: str, chat_id: int | None = None, schedule_id: int | None = None,
    retry: bool = False, source: str = "chat",
) -> Iterator[str | None]:
    """Create a request-scoped trace and restore any previous context afterwards."""
    if not _enabled():
        yield None
        return
    trace_id = uuid.uuid4().hex[:16]
    context = {
        "trace_id": trace_id,
        "chat_id": chat_id,
        "schedule_id": schedule_id,
        "source": source,
    }
    token = _TRACE_CONTEXT.set(context)
    trace_event(
        "request.started", command=command, chat_id=chat_id,
        schedule_id=schedule_id, retry=bool(retry), source=source,
    )
    try:
        yield trace_id
    except Exception as exc:
        trace_event("request.crashed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        trace_event("request.finished")
        _TRACE_CONTEXT.reset(token)


def text_fingerprint(value: str) -> str:
    """Stable short digest for correlating prompt variants without logging secrets."""
    return hashlib.sha256(str(value).encode("utf-8", errors="replace")).hexdigest()[:16]
