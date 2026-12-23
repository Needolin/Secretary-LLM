from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Application.Agents.OrchestratorAgent.Agent import OrchestratorAgent
from Application.Agents.PlannerAgent.Agent import PlannerAgent
from Application.Database import database


class PlannerRebalanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_file = Path(self.temp_dir.name) / "schedules.json"
        self.file_patch = patch.object(database, "SCHEDULES_FILE", self.data_file)
        self.file_patch.start()
        database.ensure_data_file()
        self.schedule_id = database.create_schedule("Неделя", "Week")["id"]

    def tearDown(self) -> None:
        self.file_patch.stop()
        self.temp_dir.cleanup()

    def add_event(self, title: str, day: int, start: int, end: int, color: str) -> dict:
        return database.add_event(self.schedule_id, {
            "title": title,
            "description": f"Описание {title}",
            "day_index": day,
            "start_time_in_minutes": day * 1440 + start,
            "end_time_in_minutes": day * 1440 + end,
            "color": color,
        })

    def test_rebalance_moves_only_overflow_and_preserves_event_fields(self) -> None:
        first = self.add_event("Лекция", 0, 9 * 60, 10 * 60, "#A78BFA")
        second = self.add_event("Тренировка", 0, 12 * 60, 13 * 60, "#FB923C")
        other = self.add_event("Встреча", 1, 10 * 60, 11 * 60, "#2DD4BF")
        deadline = database.create_task(self.schedule_id, {
            "title": "Сдать код", "deadline": "2026-12-20", "priority": "high",
        })
        before_ids = {item["id"] for item in database.get_events(self.schedule_id)}

        result = database.rebalance_events(self.schedule_id, max_events_per_day=1)

        self.assertTrue(result["success"])
        self.assertEqual(result["moved_count"], 1)
        events = database.get_events(self.schedule_id)
        self.assertEqual({item["id"] for item in events}, before_ids)
        counts = {}
        for item in events:
            counts[item["day_index"]] = counts.get(item["day_index"], 0) + 1
        self.assertTrue(all(count <= 1 for count in counts.values()))

        by_id = {item["id"]: item for item in events}
        self.assertEqual(by_id[first["id"]]["day_index"], 0)
        self.assertEqual(by_id[other["id"]]["day_index"], 1)
        moved = by_id[second["id"]]
        self.assertNotEqual(moved["day_index"], 0)
        self.assertEqual(moved["title"], "Тренировка")
        self.assertEqual(moved["description"], "Описание Тренировка")
        self.assertEqual(moved["color"], "#FB923C")
        self.assertEqual(moved["start_time_in_minutes"] % 1440, 12 * 60)
        self.assertEqual(moved["end_time_in_minutes"] - moved["start_time_in_minutes"], 60)
        self.assertEqual(database.get_task(self.schedule_id, deadline["id"])["title"], "Сдать код")

    def test_existing_monday_item_plus_weekday_series_becomes_one_event_per_day(self) -> None:
        self.add_event("Существующее событие", 0, 9 * 60, 10 * 60, "#A78BFA")
        for day in range(5):
            self.add_event("Тренировка", day, 12 * 60, 14 * 60, "#FB923C")
        before = database.get_events(self.schedule_id)
        before_ids = {item["id"] for item in before}

        result = database.rebalance_events(self.schedule_id, max_events_per_day=1)

        after = database.get_events(self.schedule_id)
        counts = {}
        for item in after:
            counts[item["day_index"]] = counts.get(item["day_index"], 0) + 1
        self.assertTrue(result["success"], result)
        self.assertEqual(len(after), 6)
        self.assertEqual({item["id"] for item in after}, before_ids)
        self.assertTrue(all(count <= 1 for count in counts.values()), counts)
        self.assertEqual(counts.get(0), 1)
        self.assertEqual(counts.get(1), 1)
        self.assertEqual(counts.get(2), 1)
        self.assertEqual(counts.get(3), 1)
        self.assertEqual(counts.get(4), 1)
        self.assertEqual(counts.get(5, 0) + counts.get(6, 0), 1)
        moved = next(item for item in after if item["title"] == "Существующее событие")
        self.assertEqual(moved["day_index"], 0)
        workouts = [item for item in after if item["title"] == "Тренировка"]
        self.assertEqual(len(workouts), 5)
        for item in workouts:
            self.assertEqual(item["start_time_in_minutes"] % 1440, 12 * 60)
            self.assertEqual(item["end_time_in_minutes"] - item["start_time_in_minutes"], 120)
            self.assertEqual(item["color"], "#FB923C")

    def test_rebalance_is_idempotent(self) -> None:
        self.add_event("A", 0, 9 * 60, 10 * 60, "#A78BFA")
        self.add_event("B", 0, 11 * 60, 12 * 60, "#FB923C")
        first = database.rebalance_events(self.schedule_id)
        second = database.rebalance_events(self.schedule_id)
        self.assertEqual(first["moved_count"], 1)
        self.assertFalse(second["changed"])
        self.assertEqual(second["moved_count"], 0)

    def test_over_capacity_fails_without_modifying_schedule(self) -> None:
        for index in range(8):
            self.add_event(f"Событие {index}", index % 7, 9 * 60 + index, 10 * 60 + index, "#38BDF8")
        before = database.get_schedule(self.schedule_id)["events"]
        with self.assertRaises(ValueError):
            database.rebalance_events(self.schedule_id, max_events_per_day=1)
        after = database.get_schedule(self.schedule_id)["events"]
        self.assertEqual(before, after)

    def test_day_schedule_reports_impossible_capacity(self) -> None:
        day_schedule = database.create_schedule("День", "Day")
        database.add_event(day_schedule["id"], {
            "title": "A", "start_time_in_minutes": 600, "end_time_in_minutes": 660,
        })
        database.add_event(day_schedule["id"], {
            "title": "B", "start_time_in_minutes": 720, "end_time_in_minutes": 780,
        })
        with self.assertRaisesRegex(ValueError, "максимум 1 мест"):
            database.rebalance_events(day_schedule["id"], max_events_per_day=1)

    def test_planner_has_deterministic_fallback_when_llm_is_disabled(self) -> None:
        self.add_event("A", 0, 600, 660, "#A78BFA")
        self.add_event("B", 0, 720, 780, "#FB923C")
        agent = PlannerAgent(enable_llm=False)
        result = agent.run_rebalance_with_llm({"schedule_id": self.schedule_id}, command="разбей события")
        self.assertTrue(result["success"])
        self.assertEqual(result["agent"], "PlannerAgent")
        self.assertEqual(result["moved_count"], 1)
        self.assertIsNone(result["fallback"])

    def test_orchestrator_routes_both_natural_phrasings_to_planner(self) -> None:
        self.add_event("Первое", 0, 600, 660, "#A78BFA")
        self.add_event("Второе", 0, 720, 780, "#FB923C")
        commands = [
            "в понедельник теперь два события, разбей их как-то по неделе, чтобы в каждый день было не более одного события",
            "сделай так, чтобы в каждый из дней было не более одного события",
        ]
        orchestrator = OrchestratorAgent(enable_agent_llms=False)
        for command in commands:
            self.assertTrue(orchestrator._is_rebalance_schedule_command(command), command)
        result = orchestrator.run({
            "command": commands[0],
            "schedule_id": self.schedule_id,
            "schedule": {"id": self.schedule_id, "period": "Week"},
        })
        self.assertTrue(result["success"], result)
        self.assertEqual(result["intent"]["intent"], "rebalance_schedule")
        self.assertEqual(result["agents_called"], ["PlannerAgent"])
        self.assertEqual(len(database.get_events(self.schedule_id)), 2)
        self.assertEqual(len({item["day_index"] for item in database.get_events(self.schedule_id)}), 2)

    def test_week_boundary_suggestion_moves_sunday_to_saturday(self) -> None:
        created = database.replace_recurring_events(self.schedule_id, "Тренировка", [
            {"title": "Тренировка", "description": "Повторяется каждую неделю", "day_index": day,
             "start_time_in_minutes": day * 1440 + 720, "end_time_in_minutes": day * 1440 + 810,
             "color": "#FB923C"}
            for day in (0, 3, 6)
        ])[0]
        suggestion = PlannerAgent.suggest_week_boundary_shift(self.schedule_id)
        self.assertIsNotNone(suggestion)
        self.assertEqual(suggestion["source_weekday"], 6)
        self.assertEqual(suggestion["target_label"], "субботу")
        result = PlannerAgent.move_week_boundary_series(self.schedule_id)
        self.assertTrue(result["success"], result)
        events = database.get_events(self.schedule_id)
        self.assertEqual([item["day_index"] for item in events], [0, 3, 5])
        moved = next(item for item in events if item["id"] == created[2]["id"])
        self.assertEqual(moved["start_time_in_minutes"], 5 * 1440 + 720)
        self.assertEqual(moved["end_time_in_minutes"], 5 * 1440 + 810)
        self.assertEqual(moved["color"], "#FB923C")

    def test_move_event_by_id_is_atomic_on_time_conflict(self) -> None:
        recurring = database.add_event(self.schedule_id, {
            "title": "Тренировка", "description": "Повторяется каждую неделю", "day_index": 6,
            "start_time_in_minutes": 6 * 1440 + 720, "end_time_in_minutes": 6 * 1440 + 810,
            "color": "#FB923C",
        })
        database.add_event(self.schedule_id, {
            "title": "Встреча", "description": "Разовое событие", "day_index": 5,
            "start_time_in_minutes": 5 * 1440 + 700, "end_time_in_minutes": 5 * 1440 + 800,
            "color": "#A78BFA",
        })
        before = database.get_schedule(self.schedule_id)["events"]
        with self.assertRaisesRegex(ValueError, "пересечение"):
            database.move_events_by_id(self.schedule_id, {recurring["id"]: 5})
        self.assertEqual(database.get_schedule(self.schedule_id)["events"], before)


    def test_only_orange_events_are_spread_and_other_schedule_is_untouched(self) -> None:
        schedule_id = self.schedule_id
        records = [
            ("Тренировка", 0, 12 * 60, 13 * 60, "#A78BFA"),
            ("Прогулка с девушкой", 1, 17 * 60, 20 * 60, "#FB923C"),
            ("Отдых", 2, 4 * 60, 10 * 60, "#FB923C"),
            ("Тренировка", 2, 12 * 60, 13 * 60, "#A78BFA"),
            ("Рисование", 3, 8 * 60, 13 * 60, "#FACC15"),
            ("Прогулка с девушкой", 3, 17 * 60, 20 * 60, "#FB923C"),
            ("Тренировка", 4, 12 * 60, 13 * 60, "#A78BFA"),
            ("Учёба", 5, 17 * 60, 22 * 60, "#4ADE80"),
            ("МИФИ Занятия", 6, 3 * 60, 12 * 60, "#FB7185"),
            ("Учёба", 6, 14 * 60, 19 * 60, "#4ADE80"),
        ]
        for title, day, start, end, color in records:
            self.add_event(title, day, start, end, color)

        second_schedule = database.create_schedule("Другое расписание", "Week")
        second_ids = set()
        for day in range(5):
            item = database.add_event(second_schedule["id"], {
                "title": "Учёба", "description": "Повторяется каждую неделю",
                "day_index": day, "start_time_in_minutes": day * 1440 + 8 * 60,
                "end_time_in_minutes": day * 1440 + 10 * 60, "color": "#A78BFA",
            })
            second_ids.add(item["id"])

        before = database.get_schedule(schedule_id)["events"]
        before_by_id = {item["id"]: dict(item) for item in before}
        orange_ids = {item["id"] for item in before if item["color"] == "#FB923C"}
        non_orange_before = {item["id"]: dict(item) for item in before if item["color"] != "#FB923C"}
        self.assertEqual(len(before), 10)
        self.assertEqual(len(orange_ids), 3)

        command = "перегруппируй только оранжевые события так, чтобы они стояли как можно дальше друг от друга на неделе, время выбери произвольно"
        orchestrator = OrchestratorAgent(enable_agent_llms=False)
        self.assertTrue(orchestrator._is_rebalance_schedule_command(command))
        parameters = orchestrator._schedule_optimization_parameters(schedule_id, command)
        self.assertEqual(parameters["scope_color"], "#FB923C")
        self.assertEqual(parameters["strategy"], "spread_apart")
        self.assertTrue(parameters["adjust_time"])

        result = orchestrator.run({
            "command": command,
            "schedule_id": schedule_id,
            "schedule": {"id": schedule_id, "period": "Week"},
        })
        self.assertTrue(result["success"], result)
        self.assertEqual(result["optimization_result"]["selected_count"], 3)
        self.assertEqual(result["optimization_result"]["total_events_in_schedule"], 10)

        after = database.get_schedule(schedule_id)["events"]
        after_by_id = {item["id"]: item for item in after}
        self.assertEqual(set(after_by_id), set(before_by_id))
        for event_id, original in non_orange_before.items():
            self.assertEqual(after_by_id[event_id], original)
        orange_after = [after_by_id[event_id] for event_id in orange_ids]
        days = sorted(item["day_index"] for item in orange_after)
        self.assertEqual(days, [1, 3, 5])
        self.assertEqual(result["optimization_result"]["circular_gaps"], [2, 2, 3])
        self.assertIn("вторник → вторник (12:00–15:00)", result["message"])
        for item in orange_after:
            self.assertEqual(item["color"], "#FB923C")
            self.assertEqual(item["end_time_in_minutes"] - item["start_time_in_minutes"],
                             before_by_id[item["id"]]["end_time_in_minutes"] - before_by_id[item["id"]]["start_time_in_minutes"])

        second_after = database.get_schedule(second_schedule["id"])["events"]
        self.assertEqual({item["id"] for item in second_after}, second_ids)
        self.assertTrue(all(item["day_index"] == index for index, item in enumerate(second_after)))

    def test_color_specific_spread_does_not_fall_back_to_all_events(self) -> None:
        self.add_event("A", 0, 9 * 60, 10 * 60, "#FB923C")
        self.add_event("B", 1, 9 * 60, 10 * 60, "#FB923C")
        self.add_event("C", 2, 9 * 60, 10 * 60, "#FB923C")
        other = self.add_event("Не трогать", 3, 9 * 60, 10 * 60, "#A78BFA")
        result = database.rebalance_events(
            self.schedule_id, strategy="spread_apart", scope_color="#FB923C", adjust_time=True,
        )
        self.assertTrue(result["success"])
        self.assertEqual(result["selected_count"], 3)
        after = database.get_schedule(self.schedule_id)["events"]
        self.assertEqual(next(item for item in after if item["id"] == other["id"])["day_index"], 3)
        self.assertEqual(len([item for item in after if item["color"] == "#FB923C"]), 3)


    def test_generic_minimum_daily_load_request_uses_balanced_load_pipeline(self) -> None:
        records = [
            ("Учёба", 0, 16 * 60, 18 * 60),
            ("Доктор", 1, 8 * 60, 10 * 60),
            ("Доктор", 2, 8 * 60, 10 * 60),
            ("Учёба", 2, 16 * 60, 18 * 60),
            ("Разговор с дедушкой", 3, 12 * 60, 12 * 60 + 30),
            ("Прогулка с друзьями", 4, 10 * 60, 12 * 60),
            ("Учёба", 4, 16 * 60, 18 * 60),
        ]
        original = []
        for title, day, start, end in records:
            original.append(database.add_event(self.schedule_id, {
                "title": title,
                "description": f"Описание {title}",
                "day_index": day,
                "start_time_in_minutes": day * 1440 + start,
                "end_time_in_minutes": day * 1440 + end,
                "color": "#A78BFA",
            }))
        task = database.create_task(self.schedule_id, {
            "title": "Сдать работу", "deadline": "2026-12-20", "priority": "high",
        })
        before_loads = [0] * 7
        for item in original:
            before_loads[item["day_index"]] += item["end_time_in_minutes"] - item["start_time_in_minutes"]
        before_by_id = {item["id"]: item for item in original}

        command = "перераспредели занятия по неделе так, чтобы каждый день было по минимуму загруженности"
        orchestrator = OrchestratorAgent(enable_agent_llms=False)
        self.assertTrue(orchestrator._is_rebalance_schedule_command(command))
        result = orchestrator.run({
            "command": command,
            "schedule_id": self.schedule_id,
            "schedule": {"id": self.schedule_id, "period": "Week"},
        })

        self.assertEqual(result["status"], "ok", result)
        self.assertEqual(result["intent"]["intent"], "rebalance_schedule")
        self.assertEqual(result["intent"]["strategy"], "balanced_load")
        self.assertEqual(
            result["agents_called"],
            ["TaskAgent", "PlannerAgent", "ConflictAgent", "TaskAgent", "ExplanationAgent"],
        )
        after = database.get_events(self.schedule_id)
        self.assertEqual(len(after), 7)
        self.assertEqual({item["id"] for item in after}, set(before_by_id))
        self.assertEqual(database.get_task(self.schedule_id, task["id"])["title"], "Сдать работу")
        self.assertFalse(any(item["title"] == "Занятие" for item in after))

        after_by_id = {item["id"]: item for item in after}
        after_loads = [0] * 7
        for event_id, before in before_by_id.items():
            current = after_by_id[event_id]
            duration = before["end_time_in_minutes"] - before["start_time_in_minutes"]
            after_loads[current["day_index"]] += duration
            self.assertEqual(current["title"], before["title"])
            self.assertEqual(current["description"], before["description"])
            self.assertEqual(current["color"], before["color"])
            self.assertEqual(current["start_time_in_minutes"] % 1440, before["start_time_in_minutes"] % 1440)
            self.assertEqual(current["end_time_in_minutes"] - current["start_time_in_minutes"], duration)
        self.assertEqual(max(before_loads), 240)
        self.assertEqual(max(after_loads), 120)
        self.assertTrue(all(load <= 120 for load in after_loads), after_loads)

    def test_pending_time_reply_cannot_turn_rebalance_into_seven_new_events(self) -> None:
        for title, day, start, end in (
            ("Учёба", 0, 16 * 60, 18 * 60),
            ("Доктор", 1, 8 * 60, 10 * 60),
            ("Доктор", 2, 8 * 60, 10 * 60),
            ("Учёба", 2, 16 * 60, 18 * 60),
            ("Разговор с дедушкой", 3, 12 * 60, 12 * 60 + 30),
            ("Прогулка с друзьями", 4, 10 * 60, 12 * 60),
            ("Учёба", 4, 16 * 60, 18 * 60),
        ):
            database.add_event(self.schedule_id, {
                "title": title, "day_index": day,
                "start_time_in_minutes": day * 1440 + start,
                "end_time_in_minutes": day * 1440 + end,
            })
        before_ids = {item["id"] for item in database.get_events(self.schedule_id)}
        original_request = "перераспредели занятия по неделе так, чтобы каждый день было по минимуму загруженности"
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": "13 00",
            "schedule_id": self.schedule_id,
            "schedule": {"id": self.schedule_id, "period": "Week"},
            "memory_context": {"working_state": {
                "original_command": original_request,
                "last_question": "Во сколько поставить событие?",
                "intent": {"intent": "create_event"},
            }},
        })
        self.assertEqual(result["status"], "ok", result)
        after = database.get_events(self.schedule_id)
        self.assertEqual(len(after), 7)
        self.assertEqual({item["id"] for item in after}, before_ids)
        self.assertFalse(any(item["title"] == "Занятие" for item in after))



    def test_bulk_rebalance_commit_rejects_stale_event_snapshot(self) -> None:
        from Application.Agents.TaskAgent.Agent import TaskAgent

        event = self.add_event("Учёба", 0, 16 * 60, 18 * 60, "#A78BFA")
        database.update_item(self.schedule_id, event["id"], {
            "start_time_in_minutes": 0 * 1440 + 17 * 60,
            "end_time_in_minutes": 0 * 1440 + 19 * 60,
        })
        before = database.get_schedule(self.schedule_id)["events"]
        result = TaskAgent(enable_llm=False).run({
            "action": "move_events",
            "schedule_id": self.schedule_id,
            "moves": [{
                "event_id": event["id"],
                "target_day_index": 1,
                "expected_day_index": 0,
                "expected_start_time_in_minutes": 16 * 60,
                "expected_end_time_in_minutes": 18 * 60,
            }],
        })
        self.assertFalse(result["success"])
        self.assertIn("изменилось после расчёта плана", result["message"])
        self.assertEqual(database.get_schedule(self.schedule_id)["events"], before)



    def test_load_balancing_asks_for_duration_of_untimed_event(self) -> None:
        database.add_event(self.schedule_id, {
            "title": "Дела", "day_index": 0,
        })
        before = database.get_schedule(self.schedule_id)["events"]
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": "перераспредели события по неделе, чтобы каждый день был менее загружен",
            "schedule_id": self.schedule_id,
            "schedule": {"id": self.schedule_id, "period": "Week"},
        })
        self.assertEqual(result["status"], "clarification_required", result)
        self.assertIn("не указано время или длительность", result["message"])
        self.assertEqual(database.get_schedule(self.schedule_id)["events"], before)



if __name__ == "__main__":
    unittest.main()
