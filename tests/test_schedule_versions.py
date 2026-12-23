from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Application.Database import database, schedule_versions


class ScheduleVersionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.schedule_patch = patch.object(database, "SCHEDULES_FILE", root / "schedules.json")
        self.versions_patch = patch.object(schedule_versions, "VERSIONS_FILE", root / "schedule_versions.json")
        self.schedule_patch.start()
        self.versions_patch.start()
        database.ensure_data_file()
        self.schedule = database.create_schedule("История", "Week")
        self.schedule_id = self.schedule["id"]

    def tearDown(self) -> None:
        self.versions_patch.stop()
        self.schedule_patch.stop()
        self.temp_dir.cleanup()

    def test_change_creates_before_and_after_versions(self) -> None:
        before = database.get_schedule(self.schedule_id)["events"]
        database.add_event(self.schedule_id, {
            "title": "Лекция",
            "day_index": 1,
            "start_time_in_minutes": 600,
            "end_time_in_minutes": 660,
        })
        after = database.get_schedule(self.schedule_id)["events"]

        change = schedule_versions.record_change(
            self.schedule_id, before, after, reason="Добавить лекцию"
        )

        self.assertIsNotNone(change)
        self.assertEqual(change["before_version_id"], 1)
        self.assertEqual(change["after_version_id"], 2)
        versions = schedule_versions.list_versions(self.schedule_id)
        self.assertEqual([item["id"] for item in versions], [2, 1])
        self.assertTrue(versions[0]["active"])

    def test_restore_creates_new_version_and_persists_active_context(self) -> None:
        before = database.get_schedule(self.schedule_id)["events"]
        database.add_event(self.schedule_id, {
            "title": "Тренировка",
            "day_index": 0,
            "start_time_in_minutes": 720,
            "end_time_in_minutes": 840,
        })
        after = database.get_schedule(self.schedule_id)["events"]
        schedule_versions.record_change(
            self.schedule_id, before, after, reason="Добавить тренировку"
        )

        restored = schedule_versions.restore_version(self.schedule_id, 1)

        self.assertTrue(restored["changed"])
        self.assertEqual(restored["restored_version_id"], 1)
        self.assertEqual(database.get_schedule(self.schedule_id)["events"], [])
        context = schedule_versions.get_active_context(self.schedule_id)
        self.assertEqual(context["active_version_id"], 3)
        self.assertEqual(context["restored_from_version_id"], 1)
        self.assertIn("отменённые изменения не считай действующими", context["note"])

    def test_active_context_remembers_rollback_after_later_edits(self) -> None:
        before = database.get_schedule(self.schedule_id)["events"]
        database.add_event(self.schedule_id, {
            "title": "Старая запись",
            "day_index": 0,
            "start_time_in_minutes": 600,
            "end_time_in_minutes": 660,
        })
        after = database.get_schedule(self.schedule_id)["events"]
        schedule_versions.record_change(
            self.schedule_id, before, after, reason="Добавить старую запись"
        )
        schedule_versions.restore_version(self.schedule_id, 1)

        restored_events = database.get_schedule(self.schedule_id)["events"]
        database.add_event(self.schedule_id, {
            "title": "Новая запись после возврата",
            "day_index": 2,
            "start_time_in_minutes": 720,
            "end_time_in_minutes": 780,
        })
        updated_events = database.get_schedule(self.schedule_id)["events"]
        schedule_versions.record_change(
            self.schedule_id, restored_events, updated_events,
            reason="Добавить новую запись после возврата",
        )

        context = schedule_versions.get_active_context(self.schedule_id)
        self.assertEqual(context["restored_from_version_id"], 1)
        self.assertIn("основана на возврате к версии №1", context["note"])

    def test_restoring_current_snapshot_is_idempotent(self) -> None:
        before = database.get_schedule(self.schedule_id)["events"]
        database.add_event(self.schedule_id, {
            "title": "Событие",
            "day_index": 2,
            "start_time_in_minutes": 600,
            "end_time_in_minutes": 660,
        })
        after = database.get_schedule(self.schedule_id)["events"]
        change = schedule_versions.record_change(
            self.schedule_id, before, after, reason="Создание"
        )

        restored = schedule_versions.restore_version(self.schedule_id, change["after_version_id"])

        self.assertFalse(restored["changed"])
        self.assertEqual(restored["active_version_id"], change["after_version_id"])
        self.assertEqual(len(schedule_versions.list_versions(self.schedule_id)), 2)

    def test_restore_rejects_unknown_version(self) -> None:
        with self.assertRaises(ValueError):
            schedule_versions.restore_version(self.schedule_id, 999)


if __name__ == "__main__":
    unittest.main()
