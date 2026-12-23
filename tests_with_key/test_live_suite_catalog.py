from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Application.Database import database
from tests_with_key.run_live_adversarial import _check_one, _prepare_schedule, _trace_summary

ROOT = Path(__file__).resolve().parent


class LiveAdversarialSuiteCatalogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = json.loads((ROOT / "live_scenarios.json").read_text(encoding="utf-8"))
        cls.cases = cls.catalog["cases"]

    def test_catalog_has_many_long_chains(self) -> None:
        self.assertGreaterEqual(len(self.cases), 14)
        self.assertGreaterEqual(sum(len(case["turns"]) for case in self.cases), 75)
        self.assertEqual(len({case["id"] for case in self.cases}), len(self.cases))

    def test_catalog_covers_required_risk_areas(self) -> None:
        ids = {case["id"] for case in self.cases}
        self.assertIn("weekly_colors_bulk_and_followups", ids)
        self.assertIn("manual_event_move_long_context", ids)
        self.assertIn("cross_chat_memory_after_mutation", ids)
        self.assertIn("deadline_time_color_and_rename_long_chain", ids)
        self.assertIn("ambiguous_duplicate_title_then_disambiguation", ids)
        self.assertIn("conflict_reject_then_safe_alternative", ids)
        self.assertIn("nine_events_distinct_palette_boundary", ids)
        self.assertIn("bulk_event_recolor_keeps_deadlines_and_is_idempotent", ids)
        self.assertIn("new_command_supersedes_pending_ambiguity", ids)
        self.assertIn("singular_distinct_color_phrase_does_not_open_single_color_prompt", ids)

    def test_exact_title_scenario_has_a_real_non_matching_control(self) -> None:
        case = next(c for c in self.cases if c["id"] == "exact_vs_semantic_colors_and_unresolved_scope")
        events = case["setup"]["events"]
        self.assertNotEqual(events[0]["color"], events[1]["color"])
        first_checks = case["turns"][0]["checks"]
        self.assertTrue(any(x.get("title_exact") == "Учёба" and x.get("color") == "#38BDF8" for x in first_checks))
        self.assertTrue(any(x.get("title_exact") == "Подготовка к экзамену" and x.get("color") == events[1]["color"] for x in first_checks))

    def test_color_assertion_checks_real_snapshot(self) -> None:
        before = []
        after = [
            {"id": 1, "type": "event", "title": "Учёба", "color": "#4ADE80"},
            {"id": 2, "type": "event", "title": "Доктор", "color": "#FB923C"},
        ]
        passed, _ = _check_one({"kind": "distinct_colors", "item_type": "event", "equals": 2}, before, after)
        self.assertTrue(passed)
        passed, _ = _check_one({"kind": "all_color_count", "item_type": "event", "color": "#FB923C", "equals": 1}, before, after)
        self.assertTrue(passed)

    def test_unchanged_type_assertion_catches_deadline_side_effects(self) -> None:
        before = [
            {"id": 1, "type": "event", "title": "Учёба", "color": "#A78BFA"},
            {"id": 2, "type": "task", "title": "Сдать КР", "color": "#FB7185"},
        ]
        after = [
            {"id": 1, "type": "event", "title": "Учёба", "color": "#FB923C"},
            {"id": 2, "type": "task", "title": "Сдать КР", "color": "#FB7185"},
        ]
        passed, _ = _check_one({"kind": "unchanged_type", "item_type": "task"}, before, after)
        self.assertTrue(passed)
        after[1]["color"] = "#38BDF8"
        passed, _ = _check_one({"kind": "unchanged_type", "item_type": "task"}, before, after)
        self.assertFalse(passed)

    def test_response_assertions_are_case_insensitive(self) -> None:
        result = {"message": "Назначил 7 разных цветов семи событиям."}
        passed, _ = _check_one({"kind": "message_contains_any", "values": ["7", "СЕМЬ"]}, [], [], result)
        self.assertTrue(passed)
        passed, _ = _check_one({"kind": "message_not_contains", "value": "дедлайн"}, [], [], result)
        self.assertTrue(passed)

    def test_unchanged_assertion_catches_any_side_effect(self) -> None:
        before = [{"id": 1, "type": "event", "title": "Учёба", "color": "#A78BFA"}]
        after = [{"id": 1, "type": "event", "title": "Учёба", "color": "#FB923C"}]
        passed, _ = _check_one({"kind": "unchanged", "item_type": "all"}, before, after)
        self.assertFalse(passed)

    def test_deadline_check_can_verify_exact_weekday_and_clock(self) -> None:
        task = {
            "id": 3, "type": "task", "title": "Программирование", "deadline": "2026-12-20",
            "day_index": 6, "start_time_in_minutes": 9900, "color": "#FB7185",
        }
        passed, _ = _check_one({
            "kind": "task_item", "title": "Программирование", "day_index": 6,
            "start": 9900, "color": "#FB7185", "deadline_weekday": 6,
        }, [], [task])
        self.assertTrue(passed)

    def test_every_live_scenario_fixture_builds_in_an_isolated_schedule_database(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            for index, case in enumerate(self.cases):
                path = Path(temp_dir) / f"scenario_{index}.json"
                with patch.object(database, "SCHEDULES_FILE", path):
                    database.ensure_data_file()
                    schedule = _prepare_schedule(database, case)
                    items = schedule.get("events", [])
                    expected_events = len((case.get("setup") or {}).get("events", []))
                    expected_tasks = len((case.get("setup") or {}).get("tasks", []))
                    self.assertEqual(
                        sum(item.get("type", "event") == "event" for item in items),
                        expected_events,
                        case["id"],
                    )
                    self.assertEqual(
                        sum(item.get("type") == "task" for item in items),
                        expected_tasks,
                        case["id"],
                    )

    def test_trace_summary_reads_raw_tool_arguments_and_live_success(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            trace = Path(temp_dir) / "trace.jsonl"
            records = [
                {"event": "orchestrator.route_selected", "route": "move_event"},
                {"event": "agent.tool_call.received", "agent": "TaskAgent", "tool": "execute_task_operation", "received_tool": "execute_task_operation", "raw_arguments": {"event_id": 9}},
                {"event": "agent.tool_call.completed", "agent": "TaskAgent", "tool": "execute_task_operation"},
                {"event": "agent.llm_fallback", "agent": "ExplanationAgent"},
            ]
            trace.write_text("".join(json.dumps(item) + "\n" for item in records), encoding="utf-8")
            summary = _trace_summary(trace, 0)
        self.assertEqual(summary["routes"], ["move_event"])
        self.assertEqual(summary["specialist_llm_successes"], 1)
        self.assertEqual(summary["fallback_events"], 1)
        self.assertEqual(summary["function_calls"][0]["arguments"], {"event_id": 9})

    def test_deadline_creation_can_assert_that_time_was_not_guessed(self) -> None:
        task = {"id": 4, "type": "task", "title": "Программирование", "deadline": "2026-12-20", "day_index": 6, "color": "#FB7185"}
        passed, _ = _check_one({
            "kind": "task_item", "title": "Программирование", "day_index": 6,
            "color": "#FB7185", "has_no_start_time": True,
        }, [], [task])
        self.assertTrue(passed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
