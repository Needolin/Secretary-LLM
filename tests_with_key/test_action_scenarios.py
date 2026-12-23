from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

from Application.Agents.OrchestratorAgent.Agent import OrchestratorAgent
from Application.Database import database

ROOT = Path(__file__).resolve().parents[1]
SCENARIOS = json.loads((Path(__file__).with_name("scenarios.json")).read_text(encoding="utf-8"))
CASES = {case["id"]: case for case in SCENARIOS["cases"]}


class ActionScenarioTests(unittest.TestCase):
    """Sequential create/recolor/deadline scenarios on an isolated local JSON database."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp_dir.name) / "schedules.json"
        self.db_patch = patch.object(database, "SCHEDULES_FILE", self.db_path)
        self.db_patch.start()
        database.ensure_data_file()
        self.schedule = database.create_schedule("Action scenarios", "Week")
        self.agent = OrchestratorAgent(enable_agent_llms=False)
        self.working_state: dict | None = None

    def tearDown(self) -> None:
        self.db_patch.stop()
        self.temp_dir.cleanup()

    def add_event(self, item: dict) -> dict:
        day = int(item["day_index"])
        return database.add_event(self.schedule["id"], {
            "title": item["title"],
            "description": item.get("description", ""),
            "day_index": day,
            "start_time_in_minutes": int(item["start"]),
            "end_time_in_minutes": int(item["end"]),
            "color": item.get("color", "#38BDF8"),
        })

    def turn(self, command: str) -> dict:
        existing = self.working_state
        memory = {"working_state": existing} if existing else {}
        result = self.agent.run({
            "schedule_id": self.schedule["id"],
            "schedule": database.get_schedule(self.schedule["id"]),
            "command": command,
            "memory_context": memory,
        })
        if result.get("status") in {"clarification_required", "needs_input", "confirmation_required"}:
            standalone = OrchestratorAgent._is_standalone_command(command)
            base = str(existing.get("original_command", "")).strip() if isinstance(existing, dict) and not standalone else ""
            pending = result.get("pending_action")
            if not isinstance(pending, dict) and isinstance(existing, dict):
                pending = existing.get("pending_action")
            self.working_state = {
                "original_command": " ".join(part for part in (base, command) if part).strip(),
                "pending_action": pending,
                "intent": result.get("intent"),
                "missing_fields": result.get("missing_fields", []),
            }
        else:
            self.working_state = None
        return result

    def test_create_training_then_answer_duration_and_get_count(self) -> None:
        case = CASES["create_training_with_duration_followup"]
        first = self.turn(case["turns"][0])
        self.assertEqual(first["status"], case["expected"]["statuses"][0], first)
        self.assertIn("Сколько времени", first["message"])
        self.assertEqual(database.get_schedule_items(self.schedule["id"], "event"), [])

        second = self.turn(case["turns"][1])
        expected = case["expected"]
        self.assertEqual(second["status"], expected["statuses"][1], second)
        events = database.get_schedule_items(self.schedule["id"], "event")
        self.assertEqual(len(events), expected["event_count"])
        event = events[0]
        self.assertEqual(event["title"], expected["title"])
        self.assertEqual(event["day_index"], expected["day_index"])
        self.assertEqual(event["start_time_in_minutes"], expected["start"])
        self.assertEqual(event["end_time_in_minutes"], expected["end"])
        self.assertIn("До добавления было 0 событий", second["message"])
        self.assertIn("после добавления стало 1", second["message"])

    def test_recolor_related_changes_only_matching_events(self) -> None:
        case = CASES["recolor_related_events_only"]
        setup = case["setup"]["events"]
        events = [self.add_event(item) for item in setup]
        result = self.turn(case["turns"][0])
        self.assertEqual(result["status"], case["expected"]["status"], result)
        stored = {item["id"]: item for item in database.get_schedule_items(self.schedule["id"], "event")}
        changed = [stored[item["id"]] for item in events if stored[item["id"]]["color"] == case["expected"]["changed_color"]]
        self.assertEqual(len(changed), case["expected"]["changed_count"])
        untouched = next(item for item in events if item["title"] == case["expected"]["untouched_title"])
        self.assertEqual(stored[untouched["id"]]["color"], case["expected"]["untouched_color"])
        self.assertEqual(len(database.get_schedule_items(self.schedule["id"], "event")), len(setup))

    def test_exact_title_recolor_does_not_match_description_only(self) -> None:
        case = CASES["recolor_exact_name_does_not_match_description_only"]
        exact, related = [self.add_event(item) for item in case["setup"]["events"]]
        result = self.turn(case["turns"][0])
        self.assertEqual(result["status"], case["expected"]["status"], result)
        stored = {item["id"]: item for item in database.get_schedule_items(self.schedule["id"], "event")}
        self.assertEqual(stored[exact["id"]]["color"], case["expected"]["exact_title_color"])
        self.assertEqual(stored[related["id"]]["color"], case["expected"]["related_title_unchanged_color"])

    def test_deadline_color_asks_title_then_creates_named_task_without_time(self) -> None:
        case = CASES["deadline_color_then_title_followup"]
        fixed_now = datetime(2026, 12, 13, 10, 0, tzinfo=ZoneInfo("Europe/Amsterdam"))
        with patch.object(self.agent, "_local_now", return_value=fixed_now):
            first = self.turn(case["turns"][0])
            self.assertEqual(first["status"], case["expected"]["statuses"][0], first)
            self.assertEqual(database.get_schedule_items(self.schedule["id"], "task"), [])
            second = self.turn(case["turns"][1])

        expected = case["expected"]
        self.assertEqual(second["status"], expected["statuses"][1], second)
        tasks = database.get_schedule_items(self.schedule["id"], "task")
        self.assertEqual(len(tasks), expected["task_count"])
        task = tasks[0]
        self.assertEqual(task["title"], expected["title"])
        self.assertEqual(task["deadline"], expected["deadline"])
        self.assertEqual(task["day_index"], expected["day_index"])
        self.assertEqual(task["color"], expected["color"])
        self.assertIsNone(task.get("start_time_in_minutes"))

    def test_compound_week_creation_adds_seven_events_atomically(self) -> None:
        case = CASES["create_compound_week_schedule"]
        result = self.turn(case["turns"][0])
        self.assertEqual(result["status"], case["expected"]["status"], result)
        events = database.get_schedule_items(self.schedule["id"], "event")
        self.assertEqual(len(events), case["expected"]["event_count"])
        self.assertEqual(sum(item["title"] == "Учёба" for item in events), case["expected"]["study_count"])
        self.assertEqual(sum(item["title"] == "Доктор" for item in events), case["expected"]["doctor_count"])
        self.assertEqual(sum("дедуш" in item["title"].casefold() for item in events), case["expected"]["grandfather_count"])
        self.assertEqual(sum("друз" in item["title"].casefold() for item in events), case["expected"]["friends_count"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
