from __future__ import annotations

import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

from Application.Agents.OrchestratorAgent.Agent import OrchestratorAgent
from Application.Agents.OrchestratorAgent.normalization import (
    extract_deadline_date,
    extract_weekday_indices,
    parse_duration_minutes,
    parse_single_time,
    parse_time_range,
)
from Application.Database import database
try:
    from Application.Site.app import build_rows
except ModuleNotFoundError:
    build_rows = None


class TemporalRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_file = Path(self.temp_dir.name) / "schedules.json"
        self.file_patch = patch.object(database, "SCHEDULES_FILE", self.data_file)
        self.file_patch.start()
        database.ensure_data_file()
        self.schedule = database.create_schedule("Тестовое", "Week")
        self.agent = OrchestratorAgent(enable_agent_llms=False)

    def tearDown(self) -> None:
        self.file_patch.stop()
        self.temp_dir.cleanup()

    def test_hh_mm_range_keeps_both_hour_and_minute(self) -> None:
        self.assertEqual(parse_time_range("с 12 00 до 14 30"), (720, 870))
        self.assertEqual(parse_time_range("12:00–14:30"), (720, 870))

    def test_russian_day_periods_are_preserved_in_time_range(self) -> None:
        self.assertEqual(parse_time_range("с 8 утра до 11 дня"), (480, 660))
        self.assertEqual(parse_time_range("с 8:00 утра до 11:00 дня"), (480, 660))
        self.assertEqual(parse_time_range("с 8 часов утра до 11 часов дня"), (480, 660))
        self.assertEqual(parse_time_range("с 12:00 до 17:00"), (720, 1020))
        self.assertEqual(parse_time_range("с 8 вечера до 11 вечера"), (1200, 1380))

    def test_weekday_study_event_uses_explicit_0800_to_1100_range(self) -> None:
        command = "сделай учёбу во все будние дни с 8 утра до 11 дня"
        result = self.agent.run({
            "schedule_id": self.schedule["id"],
            "schedule": self.schedule,
            "command": command,
        })
        self.assertTrue(result["success"], result)
        events = database.get_schedule_items(self.schedule["id"], "event")
        study = [item for item in events if item["title"] == "Учёба"]
        self.assertEqual([item["day_index"] for item in study], [0, 1, 2, 3, 4])
        self.assertEqual(len(study), 5)
        self.assertTrue(all(item["start_time_in_minutes"] % 1440 == 480 for item in study))
        self.assertTrue(all(item["end_time_in_minutes"] % 1440 == 660 for item in study))
        self.assertIn("08:00–11:00", result["message"])

    def test_explicit_1200_to_1700_training_remains_five_hours(self) -> None:
        command = "создай три тренировки пн ср пт с 12:00 до 17:00"
        result = self.agent.run({
            "schedule_id": self.schedule["id"],
            "schedule": self.schedule,
            "command": command,
        })
        self.assertTrue(result["success"], result)
        workouts = [item for item in database.get_schedule_items(self.schedule["id"], "event") if item["title"] == "Тренировка"]
        self.assertEqual([item["day_index"] for item in workouts], [0, 2, 4])
        self.assertTrue(all(item["end_time_in_minutes"] - item["start_time_in_minutes"] == 300 for item in workouts))

    def test_explicit_sunday_event_is_saved_at_sunday_1230_range(self) -> None:
        result = self.agent.run({
            "schedule_id": self.schedule["id"],
            "schedule": self.schedule,
            "command": 'создай событие "спорт" в воскресенье с 12 00 до 14 30',
        })
        self.assertTrue(result["success"], result)
        events = database.get_schedule_items(self.schedule["id"], "event")
        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual(event["title"], "спорт")
        self.assertEqual(event["day_index"], 6)
        self.assertEqual(event["start_time_in_minutes"], 6 * 1440 + 720)
        self.assertEqual(event["end_time_in_minutes"], 6 * 1440 + 870)
        self.assertIn("воскресенье 12:00–14:30", result["message"])

    def test_weekdays_never_include_saturday_or_sunday(self) -> None:
        for phrase in ("во все будние дни", "по будням", "в рабочие дни", "с понедельника по пятницу"):
            self.assertEqual(extract_weekday_indices(phrase), [0, 1, 2, 3, 4], phrase)

    def test_every_day_includes_all_seven_days(self) -> None:
        self.assertEqual(extract_weekday_indices("каждый день"), list(range(7)))

    def test_vsk_is_sunday(self) -> None:
        self.assertEqual(extract_weekday_indices("пн ср вск"), [0, 2, 6])

    def test_end_of_range_is_not_treated_as_duration(self) -> None:
        self.assertEqual(parse_duration_minutes("с 12 до 14 часов"), 60)
        self.assertEqual(parse_duration_minutes("в 12 часов длительностью 2 часа"), 120)

    def test_education_activity_title_is_not_generic(self) -> None:
        intent = self.agent._preparse_explicit_recurring_activity(
            "создай три события учёбы в 8 00 длительностью 5 часов во все будние дни"
        )
        self.assertEqual(intent.intent, "create_event")
        records = self.agent._build_event_records(
            intent,
            "создай три события учёбы в 8 00 длительностью 5 часов во все будние дни",
            self.schedule,
        )
        self.assertEqual({item["title"] for item in records}, {"Учёба"})
        self.assertEqual([item["day_index"] for item in records], [0, 1, 2, 3, 4])
        self.assertTrue(all(item["start_time_in_minutes"] % 1440 == 480 for item in records))
        self.assertTrue(all(item["end_time_in_minutes"] % 1440 == 780 for item in records))

    def test_deadline_sunday_is_same_calendar_sunday_and_keeps_1700(self) -> None:
        fixed_now = datetime(2026, 12, 13, 1, 3, tzinfo=ZoneInfo("Europe/Amsterdam"))
        with patch.object(self.agent, "_local_now", return_value=fixed_now):
            intent = self.agent._preparse_explicit_deadline_intent(
                "добавь дедлайн по сдаче кода в вск в 17 00 и сделай его каким-то красным оттенком",
                {"period": "Week"},
            )
            self.assertIsNotNone(intent)
            self.assertEqual(intent.deadline, "2026-12-13")
            self.assertEqual(intent.day_index, 6)
            self.assertEqual(intent.start_time_in_minutes, 6 * 1440 + 17 * 60)
            self.assertEqual(intent.color, "#FB7185")

    def test_explicit_sunday_deadline_is_saved_through_task_agent(self) -> None:
        fixed_now = datetime(2026, 12, 13, 1, 3, tzinfo=ZoneInfo("Europe/Amsterdam"))
        command = "добавь дедлайн по сдаче кода в вск в 17 00 и сделай его каким-то красным оттенком"
        with patch.object(self.agent, "_local_now", return_value=fixed_now):
            result = self.agent.run({
                "schedule_id": self.schedule["id"],
                "schedule": self.schedule,
                "command": command,
            })
        self.assertTrue(result["success"], result)
        tasks = database.get_schedule_items(self.schedule["id"], "task")
        self.assertEqual(len(tasks), 1)
        task = tasks[0]
        self.assertEqual(task["title"], "Сдача кода")
        self.assertEqual(task["deadline"], "2026-12-13")
        self.assertEqual(task["day_index"], 6)
        self.assertEqual(task["start_time_in_minutes"], 6 * 1440 + 17 * 60)
        self.assertEqual(task["color"], "#FB7185")

    @unittest.skipIf(build_rows is None, "Flask is not installed in the test environment")
    def test_deadline_sunday_is_rendered_on_sunday_at_1700(self) -> None:
        item = database.create_task(self.schedule["id"], {
            "title": "Сдача кода",
            "deadline": "2026-12-13",
            "day_index": 6,
            "start_time_in_minutes": 6 * 1440 + 17 * 60,
            "color": "#FB7185",
        })
        current = database.get_schedule(self.schedule["id"])
        rows = build_rows(current, "Week")
        sunday = rows[6]["events"]
        self.assertEqual(len(sunday), 1)
        self.assertEqual(sunday[0]["id"], item["id"])
        self.assertEqual(sunday[0]["start_label"], "17:00")
        self.assertAlmostEqual(sunday[0]["left_percent"], 17 * 60 / 1440 * 100, places=2)

    def test_created_items_rotate_default_colors(self) -> None:
        first = database.add_events(self.schedule["id"], [{
            "title": "Первое", "description": "weekly", "day_index": 0,
            "start_time_in_minutes": 600, "end_time_in_minutes": 660,
        }])[0]
        second = database.add_events(self.schedule["id"], [{
            "title": "Второе", "description": "weekly", "day_index": 1,
            "start_time_in_minutes": 2040, "end_time_in_minutes": 2100,
        }])[0]
        self.assertNotEqual(first["color"], second["color"])

    def test_single_time_parser_does_not_shift_12_00_to_midnight(self) -> None:
        self.assertEqual(parse_single_time("начало в 12 00"), 720)
        self.assertEqual(parse_single_time("в 17 00"), 1020)

    def test_sunday_deadline_resolution_from_sunday_date(self) -> None:
        now = datetime(2026, 12, 13, 1, 0, tzinfo=ZoneInfo("Europe/Amsterdam"))
        self.assertEqual(extract_deadline_date("в вск в 17 00", now).isoformat(), "2026-12-13")


if __name__ == "__main__":
    unittest.main()
