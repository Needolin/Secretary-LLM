from __future__ import annotations

import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

from Application.Agents.OrchestratorAgent.Agent import OrchestratorAgent
from Application.Database import database


class AdversarialRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.db_path = Path(self.temp.name) / "schedules.json"
        self.patch_db = patch.object(database, "SCHEDULES_FILE", self.db_path)
        self.patch_db.start()
        database.ensure_data_file()
        self.schedule = database.create_schedule("Adversarial", "Week")
        self.agent = OrchestratorAgent(enable_agent_llms=False)

    def tearDown(self) -> None:
        self.patch_db.stop()
        self.temp.cleanup()

    def add_event(self, title: str, day: int, start: int, end: int, color: str = "#38BDF8", description: str = ""):
        return database.add_event(self.schedule["id"], {
            "title": title, "description": description, "day_index": day,
            "start_time_in_minutes": day * 1440 + start,
            "end_time_in_minutes": day * 1440 + end,
            "color": color,
        })

    def run_command(self, command: str, *, memory: dict | None = None, history: list | None = None):
        return self.agent.run({
            "schedule_id": self.schedule["id"],
            "schedule": database.get_schedule(self.schedule["id"]),
            "command": command,
            "memory_context": memory or {},
            "chat_history": history or [],
        })

    def test_assign_distinct_colors_to_all_existing_events(self):
        events = [
            self.add_event(f"Событие {index}", index, 600, 660)
            for index in range(7)
        ]
        result = self.run_command("сделай все события разными цветами")
        self.assertEqual(result["status"], "ok", result)
        stored = database.get_schedule_items(self.schedule["id"], "event")
        by_id = {item["id"]: item for item in stored}
        colors = [by_id[event["id"]]["color"] for event in events]
        self.assertEqual(len(set(colors)), 7)
        self.assertEqual(len(stored), 7)
        self.assertEqual(result["intent"]["distinct_color_count"], 7)

    def test_pick_seven_colors_followup_works_without_one_color_clarification(self):
        for index in range(7):
            self.add_event(f"Событие {index}", index, 600, 660)
        result = self.run_command("выбери любые 7 цветов из тех, что есть")
        self.assertEqual(result["status"], "ok", result)
        colors = {
            item["color"] for item in database.get_schedule_items(self.schedule["id"], "event")
        }
        self.assertEqual(len(colors), 7)

    def test_existing_events_scope_recolors_every_existing_event(self):
        for index, name in enumerate(("Учёба", "Доктор", "Прогулка")):
            self.add_event(name, index, 600, 660, color="#38BDF8")
        result = self.run_command("перекрась все существующие события в оранжевый")
        self.assertEqual(result["status"], "ok", result)
        events = database.get_schedule_items(self.schedule["id"], "event")
        self.assertEqual({item["color"] for item in events}, {"#FB923C"})

    def test_all_events_added_before_phrase_is_an_explicit_all_scope(self):
        for index, name in enumerate(("Учёба", "Доктор", "Прогулка")):
            self.add_event(name, index, 600, 660, color="#38BDF8")
        result = self.run_command("перекрась все события, которые были добавлены до этого, в оранжевый")
        self.assertEqual(result["status"], "ok", result)
        events = database.get_schedule_items(self.schedule["id"], "event")
        self.assertEqual({item["color"] for item in events}, {"#FB923C"})

    def test_distinct_colors_over_palette_capacity_asks_without_partial_write(self):
        for index in range(9):
            self.add_event(f"Событие {index}", index % 7, 60 + index * 90, 90 + index * 90)
        before = database.get_schedule_items(self.schedule["id"], "event")
        result = self.run_command("сделай все события разными цветами")
        self.assertEqual(result["status"], "clarification_required", result)
        self.assertEqual(database.get_schedule_items(self.schedule["id"], "event"), before)

    def test_requested_color_count_must_match_event_count(self):
        for index in range(6):
            self.add_event(f"Событие {index}", index, 600, 660)
        before = database.get_schedule_items(self.schedule["id"], "event")
        result = self.run_command("выбери любые 7 цветов из палитры для всех событий")
        self.assertEqual(result["status"], "clarification_required", result)
        self.assertEqual(database.get_schedule_items(self.schedule["id"], "event"), before)

    def test_deadline_creation_saves_explicit_time_and_canonical_subject_title(self):
        fixed_now = datetime(2026, 12, 13, 10, 0, tzinfo=ZoneInfo("Europe/Amsterdam"))
        with patch.object(self.agent, "_local_now", return_value=fixed_now):
            result = self.run_command(
                "добавь на воскресенье дедлайн по программированию в 17 00 кораллового цвета"
            )
        self.assertEqual(result["status"], "ok", result)
        tasks = database.get_schedule_items(self.schedule["id"], "task")
        self.assertEqual(len(tasks), 1)
        task = tasks[0]
        self.assertEqual(task["title"], "Программирование")
        self.assertEqual(task["deadline"], "2026-12-13")
        self.assertEqual(task["start_time_in_minutes"], 6 * 1440 + 17 * 60)
        self.assertEqual(task["color"], "#FB7185")

    def test_update_deadline_time_with_explicit_reference_without_pronoun(self):
        task = database.create_task(self.schedule["id"], {
            "title": "Программирование", "deadline": "2026-12-20",
            "day_index": 6, "color": "#FB7185",
        })
        memory = {
            "latest_schedule_mutation": {
                "id": 10, "status": "ok", "changed_count": 1,
                "schedule_id": self.schedule["id"],
                "intent": {"intent": "create_task", "task_id": task["id"], "title": task["title"]},
            }
        }
        result = self.run_command("измени время дедлайна до 17 00", memory=memory)
        self.assertEqual(result["status"], "ok", result)
        updated = database.get_schedule_items(self.schedule["id"], "task")[0]
        self.assertEqual(updated["start_time_in_minutes"], 6 * 1440 + 17 * 60)
        self.assertEqual(updated["deadline"], "2026-12-20")
        self.assertEqual(updated["color"], "#FB7185")


if __name__ == "__main__":
    unittest.main(verbosity=2)
