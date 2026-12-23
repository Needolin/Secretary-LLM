from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Application.Agents.OrchestratorAgent.compound_commands import parse_compound_week_schedule
from Application.Agents.OrchestratorAgent.Agent import CommandIntent, OrchestratorAgent
from Application.Database import agent_memory, database


COMPOUND_REQUEST = (
    "Составь мне расписание на неделю. По понедельникам, средам и пятницам я занят "
    "с 16:00 до 18:00 учебой. По вторникам и средам — с 08:00 до 10:00 у меня доктор. "
    "По четвергам — с 12:00 до 12:30 разговариваю с дедушкой, по пятницам — "
    "с 10:00 до 12:00 гуляю с друзьями, выпиваю"
)


class CompoundScheduleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_file = Path(self.temp_dir.name) / "schedules.json"
        self.file_patch = patch.object(database, "SCHEDULES_FILE", self.data_file)
        self.file_patch.start()
        self.memory_file_patch = patch.object(
            agent_memory, "MEMORY_DB_FILE", Path(self.temp_dir.name) / "memory.sqlite3"
        )
        self.memory_file_patch.start()
        self.memory_scope_patch = patch.object(agent_memory, "_scope", return_value="test-user")
        self.memory_scope_patch.start()
        database.ensure_data_file()
        self.schedule = database.create_schedule("Неделя", "Week")

    def tearDown(self) -> None:
        self.memory_scope_patch.stop()
        self.memory_file_patch.stop()
        self.file_patch.stop()
        self.temp_dir.cleanup()

    def test_parser_extracts_all_four_independent_activity_groups(self) -> None:
        events = parse_compound_week_schedule(COMPOUND_REQUEST)
        self.assertIsNotNone(events)
        self.assertEqual(len(events), 7)
        observed = [
            (item["title"], item["day_index"], item["start_time_in_minutes"] % 1440,
             item["end_time_in_minutes"] % 1440)
            for item in events
        ]
        self.assertEqual(observed, [
            ("Учёба", 0, 960, 1080),
            ("Доктор", 1, 480, 600),
            ("Доктор", 2, 480, 600),
            ("Учёба", 2, 960, 1080),
            ("Разговор с дедушкой", 3, 720, 750),
            ("Прогулка с друзьями", 4, 600, 720),
            ("Учёба", 4, 960, 1080),
        ])
        self.assertFalse(any("выпива" in item["title"].casefold() for item in events))
        self.assertFalse(any("выпива" in item["description"].casefold() for item in events))

    def test_orchestrator_atomically_saves_all_seven_events_without_llm(self) -> None:
        orchestrator = OrchestratorAgent(enable_agent_llms=False)
        result = orchestrator.run({
            "command": COMPOUND_REQUEST,
            "schedule_id": self.schedule["id"],
            "schedule": self.schedule,
        })
        self.assertEqual(result["status"], "ok", result)
        self.assertEqual(result["intent"]["intent"], "create_multiple_events")
        self.assertEqual(
            result["agents_called"],
            ["TaskAgent", "ConflictAgent", "TaskAgent", "ExplanationAgent"],
        )
        saved = database.get_events(self.schedule["id"])
        self.assertEqual(len(saved), 7)
        for expected_fragment in (
            "понедельник 16:00–18:00", "вторник 08:00–10:00",
            "среда 08:00–10:00", "среда 16:00–18:00",
            "четверг 12:00–12:30", "пятница 10:00–12:00",
            "пятница 16:00–18:00",
        ):
            self.assertIn(expected_fragment, result["message"])
        self.assertIn("не дедлайны", result["message"])
        self.assertEqual(
            [(item["title"], item["day_index"], item["start_time_in_minutes"] % 1440,
              item["end_time_in_minutes"] % 1440) for item in saved],
            [
                ("Учёба", 0, 960, 1080),
                ("Доктор", 1, 480, 600),
                ("Доктор", 2, 480, 600),
                ("Учёба", 2, 960, 1080),
                ("Разговор с дедушкой", 3, 720, 750),
                ("Прогулка с друзьями", 4, 600, 720),
                ("Учёба", 4, 960, 1080),
            ],
        )

    def test_batch_is_not_partially_saved_when_one_event_conflicts(self) -> None:
        database.add_event(self.schedule["id"], {
            "title": "Уже существующий приём",
            "day_index": 1,
            "start_time_in_minutes": 1 * 1440 + 8 * 60 + 30,
            "end_time_in_minutes": 1 * 1440 + 9 * 60 + 30,
        })
        before = database.get_events(self.schedule["id"])
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": COMPOUND_REQUEST,
            "schedule_id": self.schedule["id"],
            "schedule": self.schedule,
        })
        self.assertEqual(result["status"], "error")
        self.assertIn("Ничего не добавлено", result["message"])
        self.assertEqual(database.get_events(self.schedule["id"]), before)

    def test_parser_rejects_an_unparsed_group_instead_of_silently_dropping_it(self) -> None:
        malformed = COMPOUND_REQUEST.replace(
            "По четвергам — с 12:00 до 12:30 разговариваю с дедушкой",
            "По четвергам разговариваю с дедушкой",
        )
        with self.assertRaisesRegex(ValueError, "Ничего не сохранено"):
            parse_compound_week_schedule(malformed)

    def test_incomplete_compound_request_does_not_write_a_partial_week(self) -> None:
        malformed = COMPOUND_REQUEST.replace(
            "По четвергам — с 12:00 до 12:30 разговариваю с дедушкой",
            "По четвергам разговариваю с дедушкой",
        )
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": malformed,
            "schedule_id": self.schedule["id"],
            "schedule": self.schedule,
        })
        self.assertEqual(result["status"], "clarification_required")
        self.assertEqual(database.get_events(self.schedule["id"]), [])

    def test_small_relative_move_uses_conflict_and_explanation_agents(self) -> None:
        original = database.add_event(self.schedule["id"], {
            "title": "Учёба", "day_index": 0,
            "start_time_in_minutes": 16 * 60, "end_time_in_minutes": 18 * 60,
        })
        current_schedule = database.get_schedule(self.schedule["id"])
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": "Перенеси «Учёба» на 15 минут позже",
            "schedule_id": self.schedule["id"], "schedule": current_schedule,
        })
        self.assertEqual(result["status"], "ok", result)
        updated = next(item for item in database.get_events(self.schedule["id"]) if item["id"] == original["id"])
        self.assertEqual(updated["start_time_in_minutes"], 16 * 60 + 15)
        self.assertEqual(updated["end_time_in_minutes"], 18 * 60 + 15)
        self.assertEqual(result["agents_called"], ["TaskAgent", "ConflictAgent", "TaskAgent", "ExplanationAgent"])

    def test_pronoun_move_resolves_only_the_latest_single_event_from_memory(self) -> None:
        original = database.add_event(self.schedule["id"], {
            "title": "Плавание", "day_index": 2,
            "start_time_in_minutes": 12 * 60, "end_time_in_minutes": 13 * 60,
        })
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": "Перенеси его на 15 минут позже",
            "schedule_id": self.schedule["id"],
            "schedule": database.get_schedule(self.schedule["id"]),
            "memory_context": {"recent_episodes": [{
                "id": 5, "status": "ok", "changed_count": 1,
                "intent": {"intent": "create_event", "title": "Плавание"},
            }]},
        })
        self.assertEqual(result["status"], "ok", result)
        updated = next(item for item in database.get_events(self.schedule["id"]) if item["id"] == original["id"])
        self.assertEqual(updated["start_time_in_minutes"], 2 * 1440 + 12 * 60 + 15)

    def test_pronoun_reference_survives_six_read_only_turns(self) -> None:
        original = database.add_event(self.schedule["id"], {
            "title": "Плавание", "day_index": 2,
            "start_time_in_minutes": 12 * 60, "end_time_in_minutes": 13 * 60,
        })
        agent_memory.record_interaction(
            chat_id=11, schedule_id=self.schedule["id"],
            user_text="Добавь плавание в среду с 12 до 13.",
            assistant_text="Добавил плавание в среду.",
            intent={"intent": "create_event", "title": "Плавание"},
            status="ok", changed_count=1,
        )
        for index in range(6):
            agent_memory.record_interaction(
                chat_id=11, schedule_id=self.schedule["id"],
                user_text=f"Покажи расписание, вопрос {index}.",
                assistant_text="Вот текущее расписание.",
                intent={"intent": "list_schedule"},
                status="ok", changed_count=0,
            )
        memory_context = agent_memory.build_context(
            11, self.schedule["id"], "перенеси это на пять минут позже"
        )
        self.assertTrue(any(
            item.get("intent", {}).get("title") == "Плавание"
            for item in memory_context["relevant_episodes"]
        ))
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": "Перенеси это на 5 минут позже",
            "schedule_id": self.schedule["id"],
            "schedule": database.get_schedule(self.schedule["id"]),
            "memory_context": memory_context,
        })
        self.assertEqual(result["status"], "ok", result)
        updated = next(item for item in database.get_events(self.schedule["id"]) if item["id"] == original["id"])
        self.assertEqual(updated["start_time_in_minutes"], 2 * 1440 + 12 * 60 + 5)

    def test_pronoun_reference_can_use_last_schedule_mutation_from_another_chat(self) -> None:
        original = database.add_event(self.schedule["id"], {
            "title": "Плавание", "day_index": 2,
            "start_time_in_minutes": 12 * 60, "end_time_in_minutes": 13 * 60,
        })
        agent_memory.record_interaction(
            chat_id=11, schedule_id=self.schedule["id"],
            user_text="Добавь плавание в среду с 12 до 13.",
            assistant_text="Добавил плавание в среду.",
            intent={"intent": "create_event", "title": "Плавание"},
            status="ok", changed_count=1,
        )
        memory_context = agent_memory.build_context(
            22, self.schedule["id"], "перенеси это на пять минут позже"
        )
        self.assertEqual(memory_context["latest_schedule_mutation"]["chat_id"], 11)
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": "Перенеси это на 5 минут позже",
            "schedule_id": self.schedule["id"],
            "schedule": database.get_schedule(self.schedule["id"]),
            "memory_context": memory_context,
        })
        self.assertEqual(result["status"], "ok", result)
        updated = next(item for item in database.get_events(self.schedule["id"]) if item["id"] == original["id"])
        self.assertEqual(updated["start_time_in_minutes"], 2 * 1440 + 12 * 60 + 5)

    def test_newer_multi_event_batch_makes_pronoun_reference_ambiguous(self) -> None:
        original = database.add_event(self.schedule["id"], {
            "title": "Плавание", "day_index": 2,
            "start_time_in_minutes": 12 * 60, "end_time_in_minutes": 13 * 60,
        })
        before = database.get_events(self.schedule["id"])
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": "Перенеси это на 5 минут позже",
            "schedule_id": self.schedule["id"],
            "schedule": database.get_schedule(self.schedule["id"]),
            "memory_context": {"recent_episodes": [
                {"id": 1, "status": "ok", "changed_count": 1,
                 "intent": {"intent": "create_event", "title": "Плавание"}},
                {"id": 2, "status": "ok", "changed_count": 2,
                 "intent": {"intent": "create_multiple_events", "count": 2}},
            ]},
        })
        self.assertEqual(result["status"], "clarification_required")
        self.assertIn("несколько событий", result["message"])
        self.assertEqual(database.get_events(self.schedule["id"]), before)

    def test_move_of_one_recurrence_instance_uses_the_named_source_day(self) -> None:
        created = database.add_events(self.schedule["id"], [
            {"title": "Учёба", "description": "Повторяется каждую неделю", "day_index": day,
             "start_time_in_minutes": day * 1440 + 16 * 60,
             "end_time_in_minutes": day * 1440 + 18 * 60}
            for day in (0, 2, 4)
        ])
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": "Перенеси Учёбу в пятницу на 15 минут позже",
            "schedule_id": self.schedule["id"], "schedule": database.get_schedule(self.schedule["id"]),
        })
        self.assertEqual(result["status"], "ok", result)
        by_id = {item["id"]: item for item in database.get_events(self.schedule["id"])}
        self.assertEqual(by_id[created[0]["id"]]["start_time_in_minutes"], 16 * 60)
        self.assertEqual(by_id[created[1]["id"]]["start_time_in_minutes"], 2 * 1440 + 16 * 60)
        self.assertEqual(by_id[created[2]["id"]]["start_time_in_minutes"], 4 * 1440 + 16 * 60 + 15)

    def test_move_without_direction_does_not_read_minutes_as_clock_time(self) -> None:
        original = database.add_event(self.schedule["id"], {
            "title": "Учёба", "day_index": 0,
            "start_time_in_minutes": 16 * 60, "end_time_in_minutes": 18 * 60,
        })
        before = database.get_events(self.schedule["id"])
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": "Перенеси «Учёба» на 15 минут",
            "schedule_id": self.schedule["id"], "schedule": database.get_schedule(self.schedule["id"]),
        })
        self.assertEqual(result["status"], "clarification_required")
        self.assertEqual(database.get_events(self.schedule["id"]), before)

    def test_second_pronoun_move_resolves_the_event_id_from_the_previous_move(self) -> None:
        original = database.add_event(self.schedule["id"], {
            "title": "Плавание", "day_index": 2,
            "start_time_in_minutes": 12 * 60, "end_time_in_minutes": 13 * 60,
        })
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": "Перенеси это на 5 минут раньше",
            "schedule_id": self.schedule["id"],
            "schedule": database.get_schedule(self.schedule["id"]),
            "memory_context": {"recent_episodes": [{
                "id": 8, "status": "ok", "changed_count": 1,
                "intent": {"intent": "move_event", "event_id": original["id"]},
            }]},
        })
        self.assertEqual(result["status"], "ok", result)
        updated = next(item for item in database.get_events(self.schedule["id"]) if item["id"] == original["id"])
        self.assertEqual(updated["start_time_in_minutes"], 2 * 1440 + 11 * 60 + 55)

    def test_graph_task_operation_routes_create_event_through_agent_pipeline(self) -> None:
        orchestrator = OrchestratorAgent(enable_agent_llms=False)
        intent = CommandIntent(
            intent="create_event", title="Лекция", sessions_per_week=1,
            days_of_week=[0], event_start_time="10:00", estimated_duration_minutes=60,
        )
        operation = orchestrator._run_task_operation({
            "command": "Создай событие «Лекция» в понедельник с 10:00 до 11:00",
            "schedule_id": self.schedule["id"], "schedule_meta": {"period": "Week"},
            "intent": intent,
        })
        self.assertEqual(operation["status"], "ok", operation)
        self.assertNotIn("intent", operation)
        self.assertEqual(
            [item["agent"] for item in operation["agent_results"]],
            ["TaskAgent", "ConflictAgent", "TaskAgent", "ExplanationAgent"],
        )
        self.assertEqual(len(database.get_events(self.schedule["id"])), 1)

    def test_move_conflict_is_rejected_without_changing_event(self) -> None:
        event = database.add_event(self.schedule["id"], {
            "title": "Учёба", "day_index": 0,
            "start_time_in_minutes": 16 * 60, "end_time_in_minutes": 17 * 60,
        })
        database.add_event(self.schedule["id"], {
            "title": "Встреча", "day_index": 0,
            "start_time_in_minutes": 17 * 60, "end_time_in_minutes": 18 * 60,
        })
        before = database.get_events(self.schedule["id"])
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": "Перенеси «Учёба» на 15 минут позже",
            "schedule_id": self.schedule["id"], "schedule": database.get_schedule(self.schedule["id"]),
        })
        self.assertEqual(result["status"], "error")
        self.assertIn("Ничего не добавлено и не перенесено", result["message"])
        self.assertEqual(database.get_events(self.schedule["id"]), before)

    def test_standalone_command_with_discourse_prefix_is_not_merged_with_pending_request(self) -> None:
        self.assertTrue(OrchestratorAgent._is_standalone_command("А, покажи расписание"))
        self.assertTrue(OrchestratorAgent._is_standalone_command("Кстати, перенеси встречу"))
        self.assertFalse(OrchestratorAgent._is_standalone_command("в среду и пятницу"))

    def test_parser_does_not_claim_unstructured_single_event_is_compound(self) -> None:
        self.assertIsNone(parse_compound_week_schedule("Добавь встречу в среду с 10:00 до 11:00"))


if __name__ == "__main__":
    unittest.main()
