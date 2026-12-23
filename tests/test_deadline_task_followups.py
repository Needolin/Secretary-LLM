from __future__ import annotations

import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

from Application.Agents.OrchestratorAgent.Agent import OrchestratorAgent
from Application.Database import database


class DeadlineTaskFollowupTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_file = Path(self.temp_dir.name) / "schedules.json"
        self.file_patch = patch.object(database, "SCHEDULES_FILE", self.data_file)
        self.file_patch.start()
        database.ensure_data_file()
        self.schedule = database.create_schedule("Неделя", "Week")
        self.agent = OrchestratorAgent(enable_agent_llms=False)
        self.fixed_now = datetime(2026, 12, 13, 10, 0, tzinfo=ZoneInfo("Europe/Amsterdam"))

    def tearDown(self) -> None:
        self.file_patch.stop()
        self.temp_dir.cleanup()

    def test_colour_only_deadline_asks_for_title_and_does_not_create_garbage_title(self) -> None:
        with patch.object(self.agent, "_local_now", return_value=self.fixed_now):
            result = self.agent.run({
                "schedule_id": self.schedule["id"],
                "schedule": self.schedule,
                "command": "поставь дедлайн кораллового цвета на воскресенье",
            })

        self.assertEqual(result["status"], "clarification_required", result)
        self.assertIn("назвать", result["message"].casefold())
        self.assertEqual(database.get_schedule_items(self.schedule["id"], "task"), [])
        self.assertEqual(result["intent"]["color"], "#FB7185")
        self.assertEqual(result["missing_fields"], ["title"])

    def test_plain_followup_supplies_missing_deadline_title(self) -> None:
        original = "поставь дедлайн кораллового цвета на воскресенье"
        with patch.object(self.agent, "_local_now", return_value=self.fixed_now):
            first = self.agent.run({
                "schedule_id": self.schedule["id"],
                "schedule": self.schedule,
                "command": original,
            })
            self.assertEqual(first["status"], "clarification_required", first)

            second = self.agent.run({
                "schedule_id": self.schedule["id"],
                "schedule": database.get_schedule(self.schedule["id"]),
                "command": "Сдача КР по программированию",
                "memory_context": {
                    "working_state": {
                        "original_command": original,
                        "missing_fields": ["title"],
                    }
                },
            })

        self.assertEqual(second["status"], "ok", second)
        tasks = database.get_schedule_items(self.schedule["id"], "task")
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["title"], "Сдача КР по программированию")
        self.assertEqual(tasks[0]["deadline"], "2026-12-13")
        self.assertEqual(tasks[0]["day_index"], 6)
        self.assertEqual(tasks[0]["color"], "#FB7185")
        self.assertEqual(tasks[0]["priority"], "medium")
        self.assertNotIn("start_time_in_minutes", tasks[0])

    def test_pronoun_move_and_rename_updates_latest_deadline_task(self) -> None:
        task = database.create_task(self.schedule["id"], {
            "title": "кораллового цвета",
            "deadline": "2026-12-13",
            "day_index": 6,
            "color": "#FB7185",
        })
        episode = {
            "id": 12,
            "user": "поставь дедлайн кораллового цвета на воскресенье",
            "result": "Добавил задачу «кораллового цвета». Срок — 2026-12-13.",
            "status": "ok",
            "intent": {
                "intent": "create_task",
                "title": "кораллового цвета",
            },
            "changed_count": 1,
            "schedule_id": self.schedule["id"],
        }
        current_schedule = database.get_schedule(self.schedule["id"])
        result = self.agent.run({
            "schedule_id": self.schedule["id"],
            "schedule": current_schedule,
            "command": 'передвинь его на 17 00 и измени название на "сдача кр по программированию"',
            "memory_context": {
                "recent_episodes": [episode],
                "relevant_episodes": [episode],
                "latest_schedule_mutation": episode,
            },
        })

        self.assertEqual(result["status"], "ok", result)
        self.assertEqual(result["agents_called"], ["TaskAgent"])
        updated = database.get_schedule_items(self.schedule["id"], "task")[0]
        self.assertEqual(updated["id"], task["id"])
        self.assertEqual(updated["title"], "сдача кр по программированию")
        self.assertEqual(updated["deadline"], "2026-12-13")
        self.assertEqual(updated["day_index"], 6)
        self.assertEqual(updated["start_time_in_minutes"], 6 * 1440 + 17 * 60)
        self.assertEqual(updated["color"], "#FB7185")


if __name__ == "__main__":
    unittest.main()
