from __future__ import annotations

"""Optional Cloud.ru integration smoke test on an isolated temporary database."""

import json
import os
import sys
import tempfile
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = Path(__file__).resolve().parent / "reports"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> int:
    try:
        from dotenv import load_dotenv
        load_dotenv(PROJECT_ROOT / ".env", override=False)
    except ImportError:
        pass

    if not os.getenv("CLOUD_API_KEY", "").strip():
        print("Не найден CLOUD_API_KEY. Добавь его в .env и повтори запуск.")
        return 2

    from Application.Agents.OrchestratorAgent.Agent import OrchestratorAgent
    from Application.Agents.common.observability import trace_scope
    from Application.Database import database

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    trace_file = PROJECT_ROOT / "logs" / "live_test_trace.jsonl"
    trace_file.parent.mkdir(parents=True, exist_ok=True)
    trace_file.write_text("", encoding="utf-8")

    original_db_path = database.SCHEDULES_FILE
    working_state: dict[str, Any] | None = None
    turns: list[dict[str, Any]] = []
    report: dict[str, Any] = {
        "scenario": "manual_event_move_with_two_clarifications",
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "live_llm": True,
        "temporary_database": True,
        "trace_file": str(trace_file),
    }

    with tempfile.TemporaryDirectory(prefix="secretary_live_smoke_") as temp_dir:
        try:
            database.SCHEDULES_FILE = Path(temp_dir) / "schedules.json"
            database.ensure_data_file()
            schedule = database.create_schedule("Live smoke test", "Week")
            event = database.add_event(schedule["id"], {
                "title": "Репетиторство",
                "description": "",
                "day_index": 0,
                "start_time_in_minutes": 600,
                "end_time_in_minutes": 660,
                "color": "#A78BFA",
            })
            agent = OrchestratorAgent(enable_agent_llms=True)
            commands = [
                "передвинь репетиторство на вск вечер",
                "на вечер!",
                "в 18 00 начало, длительность всё та же",
            ]
            with patch.dict(os.environ, {
                "SECRETARY_AGENT_TRACE": "1",
                "SECRETARY_TRACE_FILE": str(trace_file),
                "SECRETARY_TRACE_PROMPTS": "1",
            }, clear=False):
                for index, command in enumerate(commands, start=1):
                    current_schedule = database.get_schedule(schedule["id"])
                    memory_context = {"working_state": working_state} if working_state else {}
                    with trace_scope(
                        command=command,
                        chat_id=0,
                        schedule_id=schedule["id"],
                        source="live_smoke_test",
                    ) as trace_id:
                        result = agent.run({
                            "schedule_id": schedule["id"],
                            "schedule": current_schedule,
                            "command": command,
                            "memory_context": memory_context,
                        })
                    turns.append({
                        "turn": index,
                        "command": command,
                        "status": result.get("status"),
                        "message": result.get("message"),
                        "trace_id": trace_id,
                        "agents_called": result.get("agents_called", []),
                        "agent_results": result.get("agent_results", []),
                    })
                    if result.get("status") in {"clarification_required", "needs_input", "confirmation_required"}:
                        pending = result.get("pending_action")
                        if not isinstance(pending, dict) and isinstance(working_state, dict):
                            pending = working_state.get("pending_action")
                        original = (
                            str(working_state.get("original_command", "")).strip()
                            if isinstance(working_state, dict) else ""
                        )
                        working_state = {
                            "original_command": " ".join(part for part in (original, command) if part),
                            "pending_action": pending,
                            "intent": result.get("intent"),
                        }
                    else:
                        working_state = None

            final_events = database.get_schedule_items(schedule["id"], "event")
            final = next((item for item in final_events if int(item.get("id", -1)) == int(event["id"])), None)
            expected = {
                "event_id": int(event["id"]),
                "day_index": 6,
                "start_time_in_minutes": 9720,
                "end_time_in_minutes": 9780,
                "event_count": 1,
            }
            actual = {
                "event_id": int(final["id"]) if final else None,
                "day_index": int(final["day_index"]) if final else None,
                "start_time_in_minutes": int(final["start_time_in_minutes"]) if final else None,
                "end_time_in_minutes": int(final["end_time_in_minutes"]) if final else None,
                "event_count": len(final_events),
            }
            agent_entries = [
                entry for turn in turns for entry in turn.get("agent_results", [])
            ]
            fallbacks = [
                entry for entry in agent_entries
                if entry.get("fallback") or entry.get("llm_used") is False
            ]
            successful_llm_calls = [
                entry for entry in agent_entries if entry.get("llm_used") is True
            ]
            functional_passed = actual == expected and turns[-1].get("status") == "ok"
            report.update({
                "turns": turns,
                "expected": expected,
                "actual": actual,
                "fallbacks": fallbacks,
                "successful_llm_calls": successful_llm_calls,
                "functional_passed": functional_passed,
                "live_model_confirmed": bool(successful_llm_calls),
                "passed": functional_passed and bool(successful_llm_calls),
            })
        except Exception as exc:
            report.update({
                "passed": False,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "traceback": traceback.format_exc(),
                "turns": turns,
            })
        finally:
            database.SCHEDULES_FILE = original_db_path

    json_path = REPORTS_DIR / "live_latest_report.json"
    txt_path = REPORTS_DIR / "live_latest_report.txt"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary_lines = [
        "SECRETARY-LLM — LIVE CLOUD.RU SMOKE TEST",
        f"Started: {report['started_at']}",
        f"Passed (functional + at least one real agent LLM call): {report.get('passed', False)}",
        f"Functional behavior passed: {report.get('functional_passed', False)}",
        f"Live model call confirmed: {report.get('live_model_confirmed', False)}",
        f"Successful agent LLM calls: {len(report.get('successful_llm_calls', []))}",
        f"Temporary database: {report.get('temporary_database', False)}",
        f"Trace: {trace_file}",
        "",
    ]
    for turn in report.get("turns", []):
        summary_lines.extend([
            f"Turn {turn['turn']}: {turn['status']} — {turn['command']}",
            f"  {turn.get('message', '')}",
            f"  Agents: {', '.join(turn.get('agents_called', []))}",
        ])
        for agent_result in turn.get("agent_results", []):
            summary_lines.append(f"  {agent_result}")
    if report.get("error"):
        summary_lines.extend(["", report["error"], report.get("traceback", "")])
    summary_lines.extend([
        "",
        f"Expected: {report.get('expected')}",
        f"Actual:   {report.get('actual')}",
        f"Fallbacks: {report.get('fallbacks', [])}",
        "",
        "This live test may consume Cloud.ru tokens. It uses a temporary database and never modifies your real schedules.json.",
    ])
    txt_path.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    print("\n".join(summary_lines))
    print(f"\nJSON report: {json_path}")
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
