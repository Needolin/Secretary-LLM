from __future__ import annotations

"""Run long adversarial conversations against the real configured Cloud.ru models.

Every case uses an isolated temporary schedules.json + agent-memory SQLite DB.
No production schedule/chat database is read or changed. No failed request is retried.
"""

import argparse
import copy
import json
import os
import re
import sys
import tempfile
import time
import traceback
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TEST_ROOT = Path(__file__).resolve().parent
SCENARIOS_PATH = TEST_ROOT / "live_scenarios.json"
REPORTS_DIR = TEST_ROOT / "reports"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _safe_text(value: Any) -> str:
    text = str(value or "")
    secret = os.getenv("CLOUD_API_KEY", "").strip()
    if secret:
        text = text.replace(secret, "[REDACTED_API_KEY]")
    text = re.sub(
        r"(?i)(api[_ -]?key|client[_ -]?secret|access[_ -]?token|refresh[_ -]?token|password|authorization)\s*[:=]\s*([^\s,;]+)",
        r"\1=[REDACTED]", text,
    )
    return text[:5000]


def _now_for_configured_timezone() -> datetime:
    zone_name = os.getenv("SECRETARY_TIMEZONE", "Europe/Amsterdam")
    try:
        return datetime.now(ZoneInfo(zone_name))
    except Exception:
        return datetime.now().astimezone()


def _upcoming_weekday(target: int, now: datetime | None = None) -> date:
    current = (now or _now_for_configured_timezone()).date()
    return current + timedelta(days=(target - current.weekday()) % 7)


def _prepare_schedule(database: Any, case: dict[str, Any]) -> dict[str, Any]:
    setup = case.get("setup") or {}
    schedule = database.create_schedule(
        f"LIVE TEST — {case['id']}", str(setup.get("period", "Week"))
    )
    schedule_id = int(schedule["id"])
    for event in setup.get("events", []):
        day = int(event.get("day_index", 0))
        start = int(event.get("start", day * 1440 + 600))
        end = int(event.get("end", start + 60))
        database.add_event(schedule_id, {
            "title": event["title"],
            "description": event.get("description", ""),
            "day_index": day,
            "start_time_in_minutes": start,
            "end_time_in_minutes": end,
            "color": event.get("color"),
        })
    for task in setup.get("tasks", []):
        task_payload = dict(task)
        if task_payload.get("deadline") == "@next_sunday":
            task_payload["deadline"] = _upcoming_weekday(6).isoformat()
        if "deadline" not in task_payload and "day_index" in task_payload and (case.get("source") or {}).get("kind") != "legacy":
            task_payload["deadline"] = _upcoming_weekday(int(task_payload["day_index"])).isoformat()
        database.create_task(schedule_id, task_payload)
    return database.get_schedule(schedule_id)


def _snapshot(database: Any, schedule_id: int) -> list[dict[str, Any]]:
    items = database.get_schedule_items(schedule_id, "all")
    return sorted(
        [copy.deepcopy(item) for item in items],
        key=lambda item: (str(item.get("type")), int(item.get("id", 0))),
    )


def _select_items(items: list[dict[str, Any]], check: dict[str, Any]) -> list[dict[str, Any]]:
    item_type = check.get("item_type", "all")
    selected = [item for item in items if item_type == "all" or item.get("type", "event") == item_type]
    if "title" in check:
        selected = [item for item in selected if item.get("title") == check["title"]]
    if "title_exact" in check:
        selected = [item for item in selected if item.get("title") == check["title_exact"]]
    if "title_contains" in check:
        needle = str(check["title_contains"]).casefold()
        selected = [item for item in selected if needle in str(item.get("title", "")).casefold()]
    if "title_or_description_contains" in check:
        needle = str(check["title_or_description_contains"]).casefold()
        selected = [item for item in selected if needle in (str(item.get("title", "")) + " " + str(item.get("description", ""))).casefold()]
    if "description_contains" in check:
        needle = str(check["description_contains"]).casefold()
        selected = [item for item in selected if needle in str(item.get("description", "")).casefold()]
    if "day_index" in check:
        selected = [item for item in selected if item.get("day_index") == check["day_index"]]
    if "start" in check:
        selected = [item for item in selected if item.get("start_time_in_minutes") == check["start"]]
    if "end" in check:
        selected = [item for item in selected if item.get("end_time_in_minutes") == check["end"]]
    if "color" in check:
        selected = [item for item in selected if str(item.get("color", "")).upper() == str(check["color"]).upper()]
    if "deadline" in check:
        selected = [item for item in selected if item.get("deadline") == check["deadline"]]
    if "deadline_weekday" in check:
        def weekday(item: dict[str, Any]) -> int | None:
            raw = item.get("deadline")
            try:
                return date.fromisoformat(str(raw)).weekday()
            except (TypeError, ValueError):
                return None
        selected = [item for item in selected if weekday(item) == int(check["deadline_weekday"])]
    if check.get("has_no_start_time") is True:
        selected = [item for item in selected if item.get("start_time_in_minutes") is None]
    return selected


def _check_one(
    check: dict[str, Any], before: list[dict[str, Any]], after: list[dict[str, Any]],
    result: dict[str, Any] | None = None,
) -> tuple[bool, str]:
    kind = str(check.get("kind", ""))
    if kind == "unchanged":
        passed = before == after
        return passed, f"unchanged: before={len(before)} items, after={len(after)} items"
    if kind == "unchanged_type":
        item_type = str(check.get("item_type", "all"))
        before_part = [x for x in before if item_type == "all" or x.get("type", "event") == item_type]
        after_part = [x for x in after if item_type == "all" or x.get("type", "event") == item_type]
        passed = before_part == after_part
        return passed, f"unchanged_type({item_type}): before={len(before_part)}, after={len(after_part)}, equal={passed}"
    if kind == "ids_unchanged":
        item_type = str(check.get("item_type", "all"))
        before_ids = {str(x.get("id")) for x in before if item_type == "all" or x.get("type", "event") == item_type}
        after_ids = {str(x.get("id")) for x in after if item_type == "all" or x.get("type", "event") == item_type}
        passed = before_ids == after_ids
        return passed, f"ids_unchanged({item_type}): before={sorted(before_ids)}, after={sorted(after_ids)}"
    if kind == "event_fields_preserved":
        before_events = {str(x.get("id")): x for x in before if x.get("type", "event") == "event"}
        after_events = {str(x.get("id")): x for x in after if x.get("type", "event") == "event"}
        if set(before_events) != set(after_events):
            return False, f"event_fields_preserved: IDs differ before={sorted(before_events)}, after={sorted(after_events)}"
        fields = ("title", "description", "color")
        failures = []
        for item_id, old in before_events.items():
            new = after_events[item_id]
            for field in fields:
                if old.get(field) != new.get(field):
                    failures.append(f"id={item_id} field={field}: {old.get(field)!r} -> {new.get(field)!r}")
            old_start, new_start = old.get("start_time_in_minutes"), new.get("start_time_in_minutes")
            old_end, new_end = old.get("end_time_in_minutes"), new.get("end_time_in_minutes")
            if old_start is not None and new_start is not None and int(old_start) % 1440 != int(new_start) % 1440:
                failures.append(f"id={item_id} clock changed")
            if old_start is not None and old_end is not None and new_start is not None and new_end is not None:
                if int(old_end) - int(old_start) != int(new_end) - int(new_start):
                    failures.append(f"id={item_id} duration changed")
        return not failures, "event_fields_preserved: " + ("; ".join(failures) if failures else "all IDs, titles, descriptions, colors, clock times and durations preserved")
    if kind == "max_daily_load_minutes":
        selected = [x for x in after if x.get("type", "event") == "event"]
        daily: dict[int, int] = {}
        for item in selected:
            start, end = item.get("start_time_in_minutes"), item.get("end_time_in_minutes")
            if start is None or end is None:
                continue
            day = int(item.get("day_index", int(start) // 1440))
            daily[day] = daily.get(day, 0) + max(0, int(end) - int(start))
        maximum = max(daily.values(), default=0)
        expected = int(check["maximum"])
        passed = maximum <= expected
        return passed, f"max_daily_load_minutes={maximum}, expected <= {expected}; daily={daily}"
    if kind == "message_contains_any":
        message = str((result or {}).get("message", "")).casefold()
        values = [str(x).casefold() for x in check.get("values", [])]
        passed = any(value in message for value in values)
        return passed, f"message_contains_any({values}): message={message!r}"
    if kind == "message_not_contains":
        message = str((result or {}).get("message", "")).casefold()
        value = str(check.get("value", "")).casefold()
        passed = value not in message
        return passed, f"message_not_contains({value!r}): message={message!r}"
    item_type = check.get("item_type", "all")
    selected = [x for x in after if item_type == "all" or x.get("type", "event") == item_type]
    if kind == "count":
        passed = len(selected) == int(check["equals"])
        return passed, f"count({item_type})={len(selected)}, expected={check['equals']}"
    if kind == "distinct_colors":
        colors = {str(x.get("color", "")).upper() for x in selected}
        passed = len(colors) == int(check["equals"])
        return passed, f"distinct colors={len(colors)}, expected={check['equals']}"
    if kind == "all_color":
        expected = str(check["color"]).upper()
        passed = len(selected) == int(check["equals"]) and all(str(x.get("color", "")).upper() == expected for x in selected)
        return passed, f"all_color: {sum(str(x.get('color','')).upper()==expected for x in selected)}/{len(selected)} match {expected}; expected count={check['equals']}"
    if kind == "all_color_count":
        expected = str(check["color"]).upper()
        actual = sum(str(x.get("color", "")).upper() == expected for x in selected)
        passed = actual == int(check["equals"])
        return passed, f"color count {expected}={actual}, expected={check['equals']}"
    if kind == "matching_color":
        matched = _select_items(selected, check)
        expected_color = str(check["color"]).upper()
        actual = sum(str(x.get("color", "")).upper() == expected_color for x in matched)
        passed = len(matched) == int(check["equals"]) and actual == int(check["equals"])
        return passed, f"matching items={len(matched)}, color matches={actual}, expected={check['equals']}"
    if kind == "event_window":
        matches = _select_items(after, check)
        if len(matches) != 1:
            return False, f"event_window: expected one item, got {len(matches)}"
        start=matches[0].get("start_time_in_minutes")
        end=matches[0].get("end_time_in_minutes")
        ok = isinstance(start,int) and isinstance(end,int) and check["min_start"]<=start and end<=check["max_end"] and end-start==check["duration"]
        return ok, f"event_window: {start}–{end}, expected interval {check['min_start']}–{check['max_end']} duration {check['duration']}"
    if kind in {"item", "task_item"}:
        expected_type = "task" if kind == "task_item" else item_type
        query = dict(check)
        query["item_type"] = expected_type
        matched = _select_items(after, query)
        if "start" in check:
            matched = [x for x in matched if x.get("start_time_in_minutes") == check["start"]]
        if "end" in check:
            matched = [x for x in matched if x.get("end_time_in_minutes") == check["end"]]
        passed = len(matched) == 1
        details = matched[0] if matched else None
        return passed, f"item lookup matched={len(matched)}, expected exactly one; item={details}"
    return False, f"Unknown check kind: {kind}"


def _trace_line_count(path: Path) -> int:
    try:
        return len(path.read_text(encoding="utf-8").splitlines())
    except OSError:
        return 0


def _trace_summary(path: Path, start_line: int) -> dict[str, Any]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()[start_line:]
    except OSError:
        lines = []
    records: list[dict[str, Any]] = []
    for line in lines:
        try:
            item = json.loads(line)
            if isinstance(item, dict):
                records.append(item)
        except json.JSONDecodeError:
            continue
    llm_intents = [
        item for item in records
        if item.get("event") == "orchestrator.intent_recognized"
        and item.get("source") == "llm_structured_output"
    ]
    routes = [
        item.get("route") or item.get("destination") or item.get("intent")
        for item in records
        if item.get("event") in {"orchestrator.route_selected", "orchestrator.graph_route"}
    ]
    tool_calls = [
        {
            "tool": item.get("received_tool") or item.get("tool"),
            "agent": item.get("agent"),
            "arguments": item.get("raw_arguments") or item.get("arguments") or {},
        }
        for item in records if item.get("event") == "agent.tool_call.received"
    ]
    usage_events = [
        item for item in records
        if item.get("event") in {"orchestrator.model_response", "agent.model_response"}
    ]
    input_values = [int(item["input_count"]) for item in usage_events if item.get("input_count") is not None]
    output_values = [int(item["output_count"]) for item in usage_events if item.get("output_count") is not None]
    total_values = [int(item["total_count"]) for item in usage_events if item.get("total_count") is not None]
    agent_names = sorted({str(item.get("agent") or "unknown") for item in usage_events})
    per_agent: dict[str, dict[str, Any]] = {}
    for agent_name in agent_names:
        own = [item for item in usage_events if str(item.get("agent") or "unknown") == agent_name]
        own_input = [int(item["input_count"]) for item in own if item.get("input_count") is not None]
        own_output = [int(item["output_count"]) for item in own if item.get("output_count") is not None]
        own_durations = [float(item["duration_ms"]) for item in own if item.get("duration_ms") is not None]
        per_agent[agent_name] = {
            "model_calls": len(own),
            "input_tokens": sum(own_input) if own_input else None,
            "output_tokens": sum(own_output) if own_output else None,
            "duration_ms": round(sum(own_durations), 2) if own_durations else None,
            "calls_with_usage": sum(bool(item.get("usage_available")) for item in own),
            "complete_usage_calls": sum(item.get("input_count") is not None and item.get("output_count") is not None for item in own),
            "models_observed": sorted({str(item.get("model")) for item in own if item.get("model")}),
            "successful_tool_calls": sum(
                item.get("event") == "agent.tool_call.completed" and str(item.get("agent") or "unknown") == agent_name
                for item in records
            ),
            "fallback_events": sum(
                item.get("event") == "agent.llm_fallback" and str(item.get("agent") or "unknown") == agent_name
                for item in records
            ),
        }
    model_records = [
        item for item in records
        if item.get("event") in {"agent.model_configured", "agent.model_response", "orchestrator.model_response"}
    ]
    configured_models = sorted({str(item.get("model")) for item in model_records if item.get("model")})
    return {
        "trace_records": len(records),
        "provider_errors": [{"agent":r.get("agent"), "status":r.get("http_status"), "type":r.get("error_type"), "retryable":r.get("retryable"), "will_retry":r.get("will_retry")} for r in records if r.get("event") == "agent.provider_error"],
        "orchestrator_llm_attempts": sum(item.get("event") == "orchestrator.intent_parser.started" for item in records),
        "orchestrator_llm_successes": len(llm_intents),
        "specialist_llm_successes": sum(item.get("event") == "agent.tool_call.completed" for item in records),
        "fallback_events": sum(item.get("event") == "agent.llm_fallback" for item in records),
        "tool_call_failures": sum(
            item.get("event") in {
                "agent.tool_call.model_error", "agent.tool_call.rejected",
                "agent.tool_call.execution_error",
            } for item in records
        ),
        "configured_models": configured_models,
        "token_usage": {
            "input_tokens": sum(input_values) if input_values else None,
            "output_tokens": sum(output_values) if output_values else None,
            "total_tokens": sum(total_values) if total_values else (
                sum(input_values) + sum(output_values) if input_values and output_values else None
            ),
            "calls_with_usage": sum(bool(item.get("usage_available")) for item in usage_events),
            "model_calls": len(usage_events),
            "complete_usage_calls": sum(item.get("input_count") is not None and item.get("output_count") is not None for item in usage_events),
        },
        "per_agent": per_agent,
        "routes": routes,
        "function_calls": tool_calls,
    }


def _result_digest(result: dict[str, Any]) -> dict[str, Any]:
    agents = []
    for entry in result.get("agent_results", []) if isinstance(result.get("agent_results"), list) else []:
        if not isinstance(entry, dict):
            continue
        agents.append({
            key: entry.get(key) for key in (
                "agent", "action", "status", "llm_used", "fallback", "duration_ms", "error_type"
            ) if key in entry
        })
    return {
        "status": result.get("status"),
        "message": _safe_text(result.get("message", "")),
        "intent": result.get("intent"),
        "agents_called": result.get("agents_called", []),
        "agent_results": agents,
        "retryable": bool(result.get("retryable")),
    }


def _process_turn(
    *, agent: Any, database: Any, agent_memory: Any, schedule_id: int,
    chat_id: int, command: str, history: list[dict[str, str]],
    trace_scope: Any, trace_event: Any, trace_source: str,
) -> tuple[dict[str, Any], int, list[dict[str, str]]]:
    current_schedule = database.get_schedule(schedule_id)
    memory_context = agent_memory.build_context(chat_id, schedule_id, command)
    before = _snapshot(database, schedule_id)
    with trace_scope(
        command=command, chat_id=chat_id, schedule_id=schedule_id,
        source=trace_source,
    ) as trace_id:
        trace_event(
            "live_test.turn_started", command=command,
            history_messages=len(history),
            schedule_items=len(current_schedule.get("events", [])),
            working_state_present=bool(memory_context.get("working_state")),
        )
        result = agent.run({
            "schedule_id": schedule_id,
            "schedule": current_schedule,
            "command": command,
            "chat_history": history[-32:],
            "memory_context": memory_context,
            "schedule_version_context": {},
            "chat_id": chat_id,
        })
        if not isinstance(result, dict):
            result = {"status": "error", "message": f"Unexpected result type: {type(result).__name__}"}
        trace_event("live_test.orchestrator_result", **_result_digest(result))
    after = _snapshot(database, schedule_id)
    existing_working = memory_context.get("working_state") if isinstance(memory_context, dict) else None
    standalone = agent.__class__._is_standalone_command(command)
    base_request = str(existing_working.get("original_command", "")).strip() if isinstance(existing_working, dict) and not standalone else ""
    if result.get("status") in {"clarification_required", "needs_input", "confirmation_required"}:
        merged = " ".join(part for part in (base_request, command) if part).strip()
        pending = result.get("pending_action")
        if not isinstance(pending, dict) and isinstance(existing_working, dict) and not standalone:
            pending = existing_working.get("pending_action")
        agent_memory.save_working_state(chat_id, {
            "original_command": merged,
            "last_question": str(result.get("message", ""))[:800],
            "intent": result.get("intent"),
            "missing_fields": result.get("missing_fields", []),
            "pending_action": pending,
            "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        })
    else:
        agent_memory.clear_working_state(chat_id)
    before_ids = {str(x.get("id")): x for x in before if x.get("id") is not None}
    after_ids = {str(x.get("id")): x for x in after if x.get("id") is not None}
    changed_count = sum(before_ids.get(key) != after_ids.get(key) for key in set(before_ids) | set(after_ids))
    agent_memory.record_interaction(
        chat_id=chat_id, schedule_id=schedule_id,
        user_text=command, assistant_text=str(result.get("message", "")),
        intent=result.get("intent") if isinstance(result.get("intent"), dict) else None,
        status=str(result.get("status", "unknown")), changed_count=changed_count,
    )
    history = list(history)
    history.extend([
        {"role": "user", "content": command},
        {"role": "assistant", "content": str(result.get("message", ""))},
    ])
    return result, changed_count, history


def _run_case(case: dict[str, Any], *, index: int, total: int, trace_path: Path, trace_prompts: bool, offline: bool = False) -> dict[str, Any]:
    from Application.Agents.OrchestratorAgent.Agent import OrchestratorAgent
    from Application.Agents.common.observability import trace_event, trace_scope
    from Application.Database import agent_memory, database, schedule_versions

    case_report: dict[str, Any] = {
        "id": case["id"], "title": case.get("title", ""), "purpose": case.get("purpose", ""),
        "category": case.get("category"), "tags": case.get("tags", []), "source": case.get("source"),
        "expected_turn_count": len(case.get("turns", [])),
        "expected_state_checks": sum(sum(not str(c.get("kind", "")).startswith("message_") for c in t.get("checks", [])) for t in case.get("turns", [])) + sum(not str(c.get("kind", "")).startswith("message_") for c in case.get("final_checks", [])),
        "state_checks": [],
        "passed": True, "turns": [], "failed_checks": [],
    }
    original_schedule_path = database.SCHEDULES_FILE
    original_memory_path = agent_memory.MEMORY_DB_FILE
    base_chat_id = 1000 + index * 10
    active_chat_id = base_chat_id
    history: list[dict[str, str]] = []
    working_case_temp = tempfile.TemporaryDirectory(prefix=f"secretary_live_{case['id']}_")
    temp_root = Path(working_case_temp.name)
    try:
        with patch.object(database, "SCHEDULES_FILE", temp_root / "schedules.json"), \
             patch.object(agent_memory, "MEMORY_DB_FILE", temp_root / "agent_memory.sqlite3"), \
             patch.object(schedule_versions, "VERSIONS_FILE", temp_root / "schedule_versions.json"), \
             patch.dict(os.environ, {
                 "SECRETARY_MEMORY_SCOPE": f"live-test-{case['id']}-{datetime.now().timestamp()}",
                 "SECRETARY_AGENT_TRACE": "1",
                 "SECRETARY_TRACE_FILE": str(trace_path),
                 "SECRETARY_TRACE_PROMPTS": "1" if trace_prompts else "0",
             }, clear=False):
            database.ensure_data_file()
            schedule = _prepare_schedule(database, case)
            schedule_id = int(schedule["id"])
            agent = OrchestratorAgent(enable_agent_llms=not offline)
            case_report["schedule_id"] = schedule_id
            case_report["initial_item_count"] = len(_snapshot(database, schedule_id))
            for turn_index, turn_data in enumerate(case.get("turns", []), start=1):
                if turn_data.get("new_chat"):
                    active_chat_id += 1
                    history = []
                command = str(turn_data["command"])
                before = _snapshot(database, schedule_id)
                trace_start_line = _trace_line_count(trace_path)
                started = time.perf_counter()
                try:
                    result, changed_count, history = _process_turn(
                        agent=agent, database=database, agent_memory=agent_memory,
                        schedule_id=schedule_id, chat_id=active_chat_id,
                        command=command, history=history,
                        trace_scope=trace_scope, trace_event=trace_event,
                        trace_source=f"live_adversarial:{case['id']}",
                    )
                    after = _snapshot(database, schedule_id)
                    digest = _result_digest(result)
                    elapsed = time.perf_counter() - started
                    allowed = turn_data.get("expect_status", ["ok"])
                    turn_passed = result.get("status") in allowed
                    turn_failures: list[str] = []
                    if not turn_passed:
                        turn_failures.append(f"status={result.get('status')!r}, expected one of {allowed!r}")
                    infrastructure_error = result.get("status") in {"provider_access_error", "provider_unavailable", "configuration_error", "runner_error"} or bool(result.get("retryable")) or "Не удалось обработать команду через LLM" in str(result.get("message", ""))
                    if infrastructure_error:
                        turn_failures.append("Infrastructure/provider failure; not a valid refusal.")
                    for check in turn_data.get("checks", []):
                        ok, details = _check_one(check, before, after, result=result)
                        if not str(check.get("kind", "")).startswith("message_"):
                            case_report["state_checks"].append({"kind": check["kind"], "passed": ok, "turn": turn_index})
                        if not ok:
                            turn_failures.append(details)
                    turn_report = {
                        "turn": turn_index, "chat_id": active_chat_id,
                        "command": command, "elapsed_seconds": round(elapsed, 3),
                        **digest, "trace_summary": _trace_summary(trace_path, trace_start_line),
                        "changed_count": changed_count,
                        "item_count_before": len(before), "item_count_after": len(after),
                        "passed": not turn_failures, "failures": turn_failures,
                    }
                    case_report["turns"].append(turn_report)
                    if infrastructure_error:
                        case_report["infrastructure_error"] = True
                    if turn_failures:
                        case_report["passed"] = False
                        case_report["failed_checks"].extend([f"turn {turn_index}: {item}" for item in turn_failures])
                except Exception as exc:
                    case_report["passed"] = False
                    err = _safe_text(f"{type(exc).__name__}: {exc}")
                    trace_event("live_test.runner_exception", turn=turn_index, error_type=type(exc).__name__, error=err, traceback=_safe_text(traceback.format_exc()))
                    case_report["turns"].append({
                        "turn": turn_index, "command": command, "status": "runner_error",
                        "message": err, "passed": False,
                    })
                    case_report["failed_checks"].append(f"turn {turn_index}: runner exception {err}")
                    break
            final_items = _snapshot(database, schedule_id)
            case_report["final_item_count"] = len(final_items)
            case_report["final_items"] = final_items
            for check in case.get("final_checks", []):
                ok, details = _check_one(check, final_items, final_items)
                if not str(check.get("kind", "")).startswith("message_"):
                    case_report["state_checks"].append({"kind": check["kind"], "passed": ok, "turn": "final"})
                if not ok:
                    case_report["passed"] = False
                    case_report["failed_checks"].append(f"final: {details}")
            # Count successful live model tool calls separately from deterministic paths.
            all_agent_results = [
                entry for turn in case_report["turns"]
                for entry in turn.get("agent_results", [])
                if isinstance(entry, dict)
            ]
            case_report["successful_specialist_llm_calls"] = sum(
                turn.get("trace_summary", {}).get("specialist_llm_successes", 0)
                for turn in case_report["turns"]
            )
            case_report["agent_reported_llm_successes"] = sum(entry.get("llm_used") is True for entry in all_agent_results)
            case_report["deterministic_or_fallback_calls"] = sum(entry.get("llm_used") is False or bool(entry.get("fallback")) for entry in all_agent_results)
            case_report["successful_orchestrator_llm_calls"] = sum(
                turn.get("trace_summary", {}).get("orchestrator_llm_successes", 0)
                for turn in case_report["turns"]
            )
            case_report["function_calls"] = sum(
                len(turn.get("trace_summary", {}).get("function_calls", []))
                for turn in case_report["turns"]
            )
            case_report["fallback_events"] = sum(
                turn.get("trace_summary", {}).get("fallback_events", 0)
                for turn in case_report["turns"]
            )
            case_report["trace_prompts_enabled"] = trace_prompts
    except Exception as exc:
        case_report["passed"] = False
        case_report["runner_error"] = _safe_text(f"{type(exc).__name__}: {exc}")
        case_report["traceback"] = _safe_text(traceback.format_exc())
    finally:
        database.SCHEDULES_FILE = original_schedule_path
        agent_memory.MEMORY_DB_FILE = original_memory_path
        working_case_temp.cleanup()
    return case_report


def _render_text(report: dict[str, Any]) -> str:
    summary = report["summary"]
    lines = [
        "SECRETARY-LLM — CLOUD.RU ADVERSARIAL TEST REPORT",
        f"Started: {report['started_at']}",
        f"Cases: {summary['cases_run']} | Passed: {summary['cases_passed']} | Failed: {summary['cases_failed']}",
        f"Turns: {summary['turns_run']} | Passed: {summary['turns_passed']} | Failed: {summary['turns_failed']}",
        f"Orchestrator LLM successes: {summary['successful_orchestrator_llm_calls']}",
        f"Specialist LLM successes: {summary['successful_specialist_llm_calls']}",
        f"Function calls: {summary['function_calls']} | Fallback events: {summary['fallback_events']}",
        f"Deterministic/fallback agent calls: {summary['deterministic_or_fallback_calls']}",
        f"Trace: {report['trace_file']}",
        "",
        "NOTE: hidden chain-of-thought is not recorded. Trace includes routes, work orders (if enabled), "
        "validated function calls, arguments, results, errors and timings.",
        "",
    ]
    for case in report.get("cases", []):
        lines.append(f"[{ 'PASS' if case['passed'] else 'FAIL' }] {case['id']} — {case.get('title','')}")
        for turn in case.get("turns", []):
            lines.append(f"  {turn.get('turn')}. {turn.get('status')} ({turn.get('elapsed_seconds', 0)}s): {turn.get('command','')}")
            if turn.get("message"):
                lines.append(f"     {turn['message']}")
            if turn.get("agents_called"):
                lines.append(f"     agents: {', '.join(map(str, turn['agents_called']))}")
            trace = turn.get("trace_summary", {})
            if trace:
                routes = trace.get("routes", [])
                if routes:
                    lines.append(f"     routes: {' -> '.join(map(str, routes))}")
                if trace.get("function_calls"):
                    tools = [f"{call.get('agent')}.{call.get('tool')}" for call in trace["function_calls"]]
                    lines.append(f"     function calls: {', '.join(tools)}")
                lines.append(
                    "     live LLM: orchestrator "
                    f"{trace.get('orchestrator_llm_successes', 0)}/"
                    f"{trace.get('orchestrator_llm_attempts', 0)}; specialists "
                    f"{trace.get('specialist_llm_successes', 0)}; fallbacks "
                    f"{trace.get('fallback_events', 0)}; tool errors "
                    f"{trace.get('tool_call_failures', 0)}"
                )
            for failure in turn.get("failures", []):
                lines.append(f"     ASSERTION FAILED: {failure}")
        for failure in case.get("failed_checks", []):
            lines.append(f"  FAIL: {failure}")
        if case.get("runner_error"):
            lines.append(f"  RUNNER ERROR: {case['runner_error']}")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Long adversarial test chains using real configured Cloud.ru LLMs.")
    parser.add_argument("--case", action="append", help="Run only this scenario ID. Can be repeated.")
    parser.add_argument("--limit", type=int, default=0, help="Run only the first N cases after filtering.")
    parser.add_argument("--list", action="store_true", help="List scenarios without calling Cloud.ru.")
    parser.add_argument("--no-trace-prompts", action="store_true", help="Do not save full agent work orders; keep operational trace only.")
    parser.add_argument("--stop-on-failure", action="store_true", help="Stop after the first failed case.")
    parser.add_argument(
        "--allow-deterministic-only", action="store_true",
        help="Do not fail a case when no successful live specialist Function Calling call is observed.",
    )
    args = parser.parse_args()

    try:
        from dotenv import load_dotenv
        load_dotenv(PROJECT_ROOT / ".env", override=False)
    except ImportError:
        pass

    scenarios = json.loads(SCENARIOS_PATH.read_text(encoding="utf-8"))
    cases = scenarios.get("cases", [])
    if args.case:
        wanted = set(args.case)
        cases = [case for case in cases if case.get("id") in wanted]
        missing = wanted - {case.get("id") for case in cases}
        if missing:
            print("Unknown scenario IDs:", ", ".join(sorted(missing)))
            return 2
    if args.limit > 0:
        cases = cases[:args.limit]
    if args.list:
        for case in cases:
            print(f"{case['id']} — {case.get('title','')} ({len(case.get('turns', []))} turns)")
        print(f"Total cases: {len(cases)}; turns: {sum(len(c.get('turns', [])) for c in cases)}")
        return 0
    if not os.getenv("CLOUD_API_KEY", "").strip():
        print("Не найден CLOUD_API_KEY. Добавь его в .env в корне проекта. Ключ не выводится и не включается в отчёты.")
        return 2
    import importlib.util
    required_modules = ("langchain", "langchain_openai", "langgraph", "langchain_core")
    missing_modules = [name for name in required_modules if importlib.util.find_spec(name) is None]
    if missing_modules:
        print("Не установлены зависимости для live-вызовов Cloud.ru: " + ", ".join(missing_modules))
        print("Выполни: python -m pip install -r requirements.txt")
        print("Live suite не будет запускать детерминированные fallback вместо настоящих LLM-вызовов.")
        return 2
    if not cases:
        print("Нет сценариев для запуска.")
        return 2

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    logs_dir = PROJECT_ROOT / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    trace_path = logs_dir / f"live_adversarial_trace_{timestamp}.jsonl"
    trace_path.write_text("", encoding="utf-8")

    report: dict[str, Any] = {
        "suite": scenarios.get("suite"),
        "version": scenarios.get("version"),
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "live_cloud_ru": True,
        "temporary_databases_only": True,
        "automatic_retries": False,
        "require_live_specialist_llm": not args.allow_deterministic_only,
        "trace_file": str(trace_path),
        "cases": [],
    }
    print("\nSECRETARY-LLM — CLOUD.RU ADVERSARIAL TESTS")
    print(f"Cases: {len(cases)} | Turns: {sum(len(case.get('turns', [])) for case in cases)}")
    print("Используется .env текущего проекта; ключ не выводится. Вызовы могут расходовать токены.")
    print("Каждый сценарий использует временную базу и не меняет рабочие расписания.\n")

    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] {case['id']} — {case.get('title','')}")
        result = _run_case(
            case, index=index, total=len(cases), trace_path=trace_path,
            trace_prompts=not args.no_trace_prompts,
        )
        if not args.allow_deterministic_only and result.get("successful_specialist_llm_calls", 0) == 0:
            result["passed"] = False
            result.setdefault("failed_checks", []).append(
                "No successful live specialist Function Calling call was observed in this scenario. "
                "The scenario may have run only through deterministic fallback; check dependencies, model settings and trace. "
                "Use --allow-deterministic-only only when intentionally testing fallback paths."
            )
        report["cases"].append(result)
        live_calls = result.get("successful_orchestrator_llm_calls", 0) + result.get("successful_specialist_llm_calls", 0)
        print(f"  {'PASS' if result['passed'] else 'FAIL'} | turns={len(result.get('turns', []))} | confirmed_llm_calls={live_calls}")
        if not result["passed"] and args.stop_on_failure:
            break

    all_turns = [turn for case in report["cases"] for turn in case.get("turns", [])]
    agent_calls = [entry for turn in all_turns for entry in turn.get("agent_results", []) if isinstance(entry, dict)]
    report["summary"] = {
        "cases_run": len(report["cases"]),
        "cases_passed": sum(case["passed"] for case in report["cases"]),
        "cases_failed": sum(not case["passed"] for case in report["cases"]),
        "turns_run": len(all_turns),
        "turns_passed": sum(turn.get("passed", False) for turn in all_turns),
        "turns_failed": sum(not turn.get("passed", False) for turn in all_turns),
        "successful_specialist_llm_calls": sum(
            case.get("successful_specialist_llm_calls", 0) for case in report["cases"]
        ),
        "agent_reported_llm_successes": sum(entry.get("llm_used") is True for entry in agent_calls),
        "successful_orchestrator_llm_calls": sum(
            turn.get("trace_summary", {}).get("orchestrator_llm_successes", 0)
            for turn in all_turns
        ),
        "function_calls": sum(len(turn.get("trace_summary", {}).get("function_calls", [])) for turn in all_turns),
        "fallback_events": sum(turn.get("trace_summary", {}).get("fallback_events", 0) for turn in all_turns),
        "deterministic_or_fallback_calls": sum(entry.get("llm_used") is False or bool(entry.get("fallback")) for entry in agent_calls),
        "cases_without_live_specialist_llm": sum(
            case.get("successful_specialist_llm_calls", 0) == 0 for case in report["cases"]
        ),
    }
    text_report = _render_text(report)
    json_path = REPORTS_DIR / "live_adversarial_latest.json"
    text_path = REPORTS_DIR / "live_adversarial_latest.txt"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8")
    text_path.write_text(text_report, encoding="utf-8")
    print("\n" + text_report)
    print(f"JSON: {json_path}\nTXT: {text_path}")
    return 0 if report["summary"]["cases_failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
