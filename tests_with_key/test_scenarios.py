from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Application.Agents.OrchestratorAgent.Agent import OrchestratorAgent
from Application.Agents.common.observability import trace_scope
from Application.Database import database


ROOT = Path(__file__).resolve().parents[1]
SCENARIO_FILE = Path(__file__).with_name("scenarios.json")
SCENARIO_DATA = json.loads(SCENARIO_FILE.read_text(encoding="utf-8"))
CASES = {case["id"]: case for case in SCENARIO_DATA["cases"]}


class WeeklyScheduleScenarioTests(unittest.TestCase):
    """Deterministic end-to-end conversational tests; no remote LLM is required."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.schedules_file = Path(self.temp_dir.name) / "schedules.json"
        self.db_patch = patch.object(database, "SCHEDULES_FILE", self.schedules_file)
        self.db_patch.start()
        database.ensure_data_file()
        self.schedule = database.create_schedule("Тестовое расписание", "Week")
        self.agent = OrchestratorAgent(enable_agent_llms=False)
        self.working_state: dict | None = None

    def tearDown(self) -> None:
        self.db_patch.stop()
        self.temp_dir.cleanup()

    def add_event(self, data: dict) -> dict:
        day = int(data["day_index"])
        return database.add_event(self.schedule["id"], {
            "title": data["title"],
            "description": data.get("description", ""),
            "day_index": day,
            "start_time_in_minutes": int(data["start"]),
            "end_time_in_minutes": int(data["end"]),
            "color": data.get("color", "#38BDF8"),
        })

    def seed_events(self, values: list[dict]) -> list[dict]:
        return [self.add_event(value) for value in values]

    def turn(self, command: str) -> dict:
        """Mimic the app's working-memory continuation behavior between chat turns."""
        current_schedule = database.get_schedule(self.schedule["id"])
        memory_context = {"working_state": self.working_state} if self.working_state else {}
        existing_working = self.working_state
        result = self.agent.run({
            "schedule_id": self.schedule["id"],
            "schedule": current_schedule,
            "command": command,
            "memory_context": memory_context,
        })

        if result.get("status") in {"clarification_required", "needs_input", "confirmation_required"}:
            standalone = OrchestratorAgent._is_standalone_command(command)
            base_request = (
                str(existing_working.get("original_command", "")).strip()
                if isinstance(existing_working, dict) and not standalone else ""
            )
            original = " ".join(part for part in (base_request, command) if part).strip()
            pending_action = result.get("pending_action")
            if not isinstance(pending_action, dict) and isinstance(existing_working, dict):
                pending_action = existing_working.get("pending_action")
            self.working_state = {
                "original_command": original,
                "pending_action": pending_action,
                "intent": result.get("intent"),
            }
        else:
            self.working_state = None
        return result

    def test_manual_repetitorstvo_move_asks_for_clock_time_then_resumes_same_event(self) -> None:
        case = CASES["manual_repetitorstvo_evening_move"]
        self.seed_events(case["setup"]["events"])
        initial = database.get_schedule_items(self.schedule["id"], "event")
        target = next(item for item in initial if item["title"] == "Репетиторство")
        self.assertEqual(target["id"], case["expected"]["event_id"])
        original = dict(target)

        first = self.turn(case["turns"][0])
        self.assertEqual(first["status"], "clarification_required", first)
        self.assertEqual(first["pending_action"]["kind"], "move_event")
        self.assertEqual(first["pending_action"]["event_id"], target["id"])
        self.assertEqual(database.get_schedule_items(self.schedule["id"], "event"), initial)

        second = self.turn(case["turns"][1])
        self.assertEqual(second["status"], "clarification_required", second)
        self.assertIn("точное время", second["message"].casefold())
        self.assertEqual(database.get_schedule_items(self.schedule["id"], "event"), initial)
        self.assertEqual(self.working_state["pending_action"]["event_id"], target["id"])

        third = self.turn(case["turns"][2])
        self.assertEqual(third["status"], "ok", third)
        self.assertEqual(third["intent"]["intent"], "move_event")
        self.assertEqual(third["intent"]["event_id"], target["id"])

        final_items = database.get_schedule_items(self.schedule["id"], "event")
        final = next(item for item in final_items if item["id"] == target["id"])
        expected = case["expected"]
        self.assertEqual(final["title"], expected["event_title"])
        self.assertEqual(final["day_index"], expected["final_day_index"])
        self.assertEqual(final["start_time_in_minutes"], expected["final_start"])
        self.assertEqual(final["end_time_in_minutes"], expected["final_end"])
        self.assertEqual(final["color"], expected["preserve_color"])
        self.assertEqual(final["id"], original["id"])
        self.assertEqual(len(final_items), expected["total_event_count"])
        self.assertIsNone(self.working_state)

    def test_day_only_move_keeps_original_clock_and_duration(self) -> None:
        case = CASES["day_only_move_preserves_clock"]
        event = self.add_event(case["setup"]["event"])
        result = self.turn(case["turns"][0])
        self.assertEqual(result["status"], "ok", result)
        updated = next(
            item for item in database.get_schedule_items(self.schedule["id"], "event")
            if item["id"] == event["id"]
        )
        expected = case["expected"]
        self.assertEqual(updated["day_index"], expected["day_index"])
        self.assertEqual(updated["start_time_in_minutes"], expected["start"])
        self.assertEqual(updated["end_time_in_minutes"], expected["end"])
        self.assertEqual(updated["end_time_in_minutes"] - updated["start_time_in_minutes"], expected["duration"])

    def test_conflicting_move_does_not_partially_modify_event(self) -> None:
        case = CASES["conflicting_move_is_atomic"]
        original_events = self.seed_events(case["setup"]["events"])
        before = database.get_schedule_items(self.schedule["id"], "event")
        result = self.turn(case["turns"][0])
        self.assertEqual(result["status"], case["expected"]["status"], result)
        after = database.get_schedule_items(self.schedule["id"], "event")
        self.assertEqual(after, before)
        self.assertEqual(len(after), case["expected"]["total_event_count"])
        self.assertEqual(original_events[0]["id"], after[0]["id"])

    def test_duplicate_titles_require_user_disambiguation(self) -> None:
        case = CASES["duplicate_title_asks_for_choice"]
        self.seed_events(case["setup"]["events"])
        before = database.get_schedule_items(self.schedule["id"], "event")
        result = self.turn(case["turns"][0])
        self.assertEqual(result["status"], case["expected"]["status"], result)
        self.assertIn("несколько", result["message"].casefold())
        self.assertEqual(database.get_schedule_items(self.schedule["id"], "event"), before)

    def test_pending_event_move_has_priority_over_task_update(self) -> None:
        case = CASES["pending_move_cannot_become_task_update"]
        event = self.add_event(case["setup"]["event"])
        # A task is deliberately added too. The pending event action must retain its
        # explicit event ID and must never try to update a task with the same referent.
        database.create_task(self.schedule["id"], {
            "title": "Дедлайн по лабораторной",
            "deadline": "2026-12-20",
            "day_index": 6,
            "color": "#FB7185",
        })
        first = self.turn(case["turns"][0])
        second = self.turn(case["turns"][1])
        third = self.turn(case["turns"][2])
        self.assertEqual(first["status"], "clarification_required", first)
        self.assertEqual(second["status"], "clarification_required", second)
        self.assertEqual(third["status"], "ok", third)
        self.assertEqual(third["intent"]["intent"], case["expected"]["intent"])
        updated = next(
            item for item in database.get_schedule_items(self.schedule["id"], "event")
            if item["id"] == event["id"]
        )
        self.assertEqual(updated["day_index"], case["expected"]["event_day_index"])
        self.assertEqual(updated["start_time_in_minutes"], case["expected"]["event_start"])
        self.assertEqual(updated["end_time_in_minutes"], case["expected"]["event_end"])
        self.assertEqual(len(database.get_schedule_items(self.schedule["id"], "task")), case["expected"]["task_count"] + 1)

    def test_structured_trace_records_route_entity_and_agent_calls(self) -> None:
        event = self.add_event({
            "title": "Репетиторство", "day_index": 0,
            "start": 600, "end": 660, "color": "#A78BFA",
        })
        trace_file = Path(self.temp_dir.name) / "agent_trace.jsonl"
        with patch.dict(os.environ, {"SECRETARY_AGENT_TRACE": "1", "SECRETARY_TRACE_FILE": str(trace_file)}):
            with trace_scope(
                command="передвинь репетиторство на вск в 18:00",
                chat_id=7,
                schedule_id=self.schedule["id"],
                source="tests_with_key",
            ) as trace_id:
                self.assertIsNotNone(trace_id)
                result = self.agent.run({
                    "schedule_id": self.schedule["id"],
                    "schedule": database.get_schedule(self.schedule["id"]),
                    "command": "передвинь репетиторство на вск в 18:00",
                })
        self.assertEqual(result["status"], "ok", result)
        records = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
        events = {record.get("event") for record in records}
        self.assertIn("request.started", events)
        self.assertIn("orchestrator.command_received", events)
        self.assertIn("orchestrator.entity_resolved", events)
        self.assertIn("agent.dispatch", events)
        self.assertIn("agent.result", events)
        self.assertTrue(all(record.get("trace_id") == trace_id for record in records))


if __name__ == "__main__":
    unittest.main(verbosity=2)
