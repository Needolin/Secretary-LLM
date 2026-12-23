from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from Application.Agents.OrchestratorAgent.Agent import CommandIntent, OrchestratorAgent
from Application.Agents.TaskAgent.Agent import TaskAgent
from Application.Database import database


class StaticParser:
    def __init__(self, value: CommandIntent) -> None:
        self.value = value

    def invoke(self, _messages):
        return self.value


class StaticGraph:
    def __init__(self, orchestrator: OrchestratorAgent) -> None:
        self.orchestrator = orchestrator

    def invoke(self, state: dict):
        parsed = self.orchestrator._normalise_recurring_event_intent(
            self.orchestrator._intent_parser.invoke(None), state["command"]
        )
        state = {**state, "intent": parsed}
        state["agent_results"] = [{"step": "intent_recognition", "intent": parsed.intent}]
        update = self.orchestrator._run_task_operation(state)
        traces = update.pop("agent_results", [])
        state.update(update)
        state["agent_results"].extend(traces)
        return state


class RecurringEventTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_file = Path(self.temp_dir.name) / "schedules.json"
        self.file_patch = patch.object(database, "SCHEDULES_FILE", self.data_file)
        self.file_patch.start()
        database.ensure_data_file()

    def tearDown(self) -> None:
        self.file_patch.stop()
        self.temp_dir.cleanup()

    def test_delete_all_events_is_not_captured_by_pending_recurring_clarification(self) -> None:
        history = [
            {"role": "user", "content": "создай три тренировки в пн ср вск"},
            {"role": "assistant", "content": "Уточните время начала."},
        ]
        intent, _context = OrchestratorAgent._prepare_recurring_intent("удали все события", history)
        self.assertNotEqual(intent.intent, "create_event")
        self.assertTrue(OrchestratorAgent._is_delete_all_events_command("удали все события"))

    def test_delete_all_events_command_executes_without_llm(self) -> None:
        schedule = database.create_schedule("Очистка", "Week")
        database.add_event(schedule["id"], {
            "title": "Встреча", "day_index": 1,
            "start_time_in_minutes": 600, "end_time_in_minutes": 660,
        })
        database.create_task(schedule["id"], {"title": "Дедлайн", "deadline": "2026-12-20"})
        orchestrator = OrchestratorAgent(enable_agent_llms=False)
        result = orchestrator.run({
            "schedule_id": schedule["id"],
            "command": "удали все события",
            "chat_history": [
                {"role": "user", "content": "создай три тренировки пн ср вск"},
                {"role": "assistant", "content": "Уточните время начала."},
            ],
        })
        self.assertTrue(result["success"], result)
        self.assertEqual(database.get_events(schedule["id"]), [])
        self.assertEqual(len(database.get_all_tasks(schedule["id"])), 1)

    def test_three_workouts_are_weekly_events_not_undated_tasks(self) -> None:
        schedule = database.create_schedule("Личное", "Week")
        orchestrator = OrchestratorAgent(enable_agent_llms=False)
        parser = StaticParser(CommandIntent(intent="create_task", title="Тренировки"))
        orchestrator._intent_parser = parser
        orchestrator._graph = StaticGraph(orchestrator)
        with patch.object(orchestrator, "_get_graph", return_value=orchestrator._graph):
            result = orchestrator.run({
                "command": "Добавь тренировки 3 раза в неделю, в районе дня, разбросай по неделе",
                "schedule_id": schedule["id"],
                "schedule": schedule,
            })

        self.assertEqual(result["status"], "ok", result)
        self.assertEqual(result["intent"]["intent"], "create_event")
        events = database.get_schedule_items(schedule["id"], "event")
        tasks = database.get_schedule_items(schedule["id"], "task")
        self.assertEqual(len(events), 3)
        self.assertEqual(tasks, [])
        self.assertEqual([item["day_index"] for item in events], [0, 2, 4])
        self.assertEqual(
            [(item["start_time_in_minutes"] % 1440, item["end_time_in_minutes"] % 1440) for item in events],
            [(720, 780)] * 3,
        )
        self.assertIn("а не дедлайны", result["message"])
        self.assertIn("12:00–13:00", result["message"])

    def test_month_schedule_repeats_three_days_for_four_weeks(self) -> None:
        schedule = database.create_schedule("Здоровье", "Month")
        orchestrator = OrchestratorAgent(enable_agent_llms=False)
        intent = CommandIntent(intent="create_event", title="Тренировка", sessions_per_week=3)
        records = orchestrator._build_event_records(intent, "тренировки 3 раза в неделю днём", schedule)
        created = database.add_events(schedule["id"], records)
        self.assertEqual(len(created), 12)
        self.assertEqual(
            [item["day_index"] for item in created],
            [0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25],
        )


    def test_explicit_recurring_request_is_preparsed_before_llm(self) -> None:
        intent = OrchestratorAgent._preparse_explicit_recurring_activity(
            "Добавь тренировки 3 раза в неделю, в районе дня и разбросай по неделе"
        )
        self.assertEqual(intent.intent, "create_event")
        self.assertEqual(intent.sessions_per_week, 3)
        self.assertEqual(intent.title, "Тренировка")

    def test_word_frequency_and_midday_are_parsed_without_llm_guesses(self) -> None:
        orchestrator = OrchestratorAgent(enable_agent_llms=False)
        intent = CommandIntent(
            intent="create_task",
            title="Что-то другое",
            event_start_time="16:00",
            event_end_time="18:00",
            sessions_per_week=1,
        )
        command = "Добавь тренировки три раза в неделю днём, разбросай равномерно"
        parsed = orchestrator._normalise_recurring_event_intent(intent, command)
        records = orchestrator._build_event_records(parsed, command, {"period": "Week"})

        self.assertEqual(parsed.intent, "create_event")
        self.assertEqual(parsed.sessions_per_week, 3)
        self.assertEqual([item["day_index"] for item in records], [0, 2, 4])
        self.assertEqual(
            [(item["start_time_in_minutes"] % 1440, item["end_time_in_minutes"] % 1440) for item in records],
            [(720, 780)] * 3,
        )


    def test_user_wording_beginning_middle_end_is_recognized_without_llm(self) -> None:
        command = "добавь 3 тренировки, одну в начале, одну в середине и одну в конце недели"
        intent = OrchestratorAgent._preparse_explicit_recurring_activity(command)
        self.assertEqual(intent.intent, "create_event")
        self.assertEqual(intent.sessions_per_week, 3)
        self.assertEqual(
            OrchestratorAgent._ordinal_weekday_selection(command, 3), [0, 3, 5]
        )

    def test_previous_weekday_time_and_duration_answers_are_preserved(self) -> None:
        command = "добавь 3 тренировки, одну в начале, одну в середине и одну в конце недели"
        history = [
            {"role": "user", "content": "пн ср вск"},
            {"role": "user", "content": "ну там полтора часа на твоё усмотрение в районе обеда"},
            {"role": "user", "content": "полтора часа, начало в 12 00"},
        ]
        intent = OrchestratorAgent._preparse_explicit_recurring_activity(command)
        days = OrchestratorAgent._latest_weekday_selection(history, 3)
        context = OrchestratorAgent._compose_recurring_event_context(command, history)
        intent = intent.model_copy(update={"days_of_week": days})
        records = OrchestratorAgent._build_event_records(intent, context, {"period": "Week"})
        self.assertEqual([item["day_index"] for item in records], [0, 2, 6])
        self.assertEqual(
            [(item["start_time_in_minutes"] % 1440, item["end_time_in_minutes"] % 1440) for item in records],
            [(720, 810)] * 3,
        )

    def test_complete_followup_history_saves_correct_days_without_cloud_key(self) -> None:
        schedule = database.create_schedule("Личное", "Week")
        database.add_events(schedule["id"], [
            {"title": "Событие", "description": "Повторяется каждую неделю", "day_index": day,
             "start_time_in_minutes": day * 1440 + 720, "end_time_in_minutes": day * 1440 + 780}
            for day in (0, 2, 4)
        ])
        one_time = database.add_event(schedule["id"], {
            "title": "Событие", "description": "Разовое событие", "day_index": 5,
            "start_time_in_minutes": 5 * 1440 + 600, "end_time_in_minutes": 5 * 1440 + 660,
        })
        history = [
            {"role": "user", "content": "добавь 3 тренировки, одну в начале, одну в середине и одну в конце недели"},
            {"role": "assistant", "content": "Какие конкретно дни недели вы имеете в виду?"},
            {"role": "user", "content": "пн ср вск"},
            {"role": "assistant", "content": "В какое время дня поставить тренировки?"},
            {"role": "user", "content": "ну там полтора часа на твоё усмотрение в районе обеда"},
            {"role": "assistant", "content": "Уточните время начала каждой тренировки"},
            {"role": "user", "content": "полтора часа, начало в 12 00"},
        ]
        with patch.dict("os.environ", {"CLOUD_API_KEY": ""}):
            result = OrchestratorAgent(enable_agent_llms=True).run({
                "command": "добавь 3 тренировки, одну в начале, одну в середине и одну в конце недели",
                "schedule_id": schedule["id"], "schedule": schedule, "chat_history": history,
            })
        self.assertEqual(result["status"], "ok", result)
        self.assertIn("суббота 12:00–13:00", result["message"])
        events = database.get_schedule_items(schedule["id"], "event")
        workouts = [item for item in events if item["title"] == "Тренировка"]
        self.assertEqual([item["day_index"] for item in workouts], [0, 3, 5])
        self.assertEqual(
            [(item["start_time_in_minutes"] % 1440, item["end_time_in_minutes"] % 1440) for item in workouts],
            [(720, 780)] * 3,
        )
        self.assertEqual(len([item for item in events if item["title"] == "Событие"]), 1)
        self.assertTrue(any(item["id"] == one_time["id"] for item in events))

    def test_followup_uses_structured_working_memory_not_old_assistant_text(self) -> None:
        schedule = database.create_schedule("Личное", "Week")
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": "пн ср вск, по 90 минут, начало в 12 00",
            "schedule_id": schedule["id"],
            "schedule": schedule,
            "memory_context": {
                "working_state": {
                    "original_command": "добавь 3 тренировки, одну в начале, одну в середине и одну в конце недели",
                    "missing_fields": ["days_of_week", "time"],
                }
            },
        })
        self.assertEqual(result["status"], "ok", result)
        events = database.get_events(schedule["id"])
        self.assertEqual([item["day_index"] for item in events], [0, 2, 6])
        self.assertEqual(
            [(item["start_time_in_minutes"] % 1440, item["end_time_in_minutes"] % 1440) for item in events],
            [(720, 810)] * 3,
        )

    def test_new_recurring_request_does_not_borrow_old_event_time(self) -> None:
        history = [
            {"role": "user", "content": "Добавь встречу в 10:00"},
            {"role": "assistant", "content": "Добавил встречу в 10:00."},
            {"role": "user", "content": "На два часа"},
        ]
        intent, context = OrchestratorAgent._prepare_recurring_intent(
            "Добавь тренировки 3 раза в неделю", history
        )
        self.assertEqual(intent.intent, "create_event")
        self.assertEqual(context, "Добавь тренировки 3 раза в неделю")
        records = OrchestratorAgent._build_event_records(intent, context, {"period": "Week"})
        self.assertEqual(records[0]["start_time_in_minutes"] % 1440, 720)

    def test_short_sunday_alias_vsk_is_recognized(self) -> None:
        self.assertEqual(OrchestratorAgent._extract_weekday_indices("пн ср вск"), [0, 2, 6])

    def test_nonweekly_count_does_not_become_a_recurring_schedule(self) -> None:
        intent = OrchestratorAgent._preparse_explicit_recurring_activity("Добавь 3 тренировки")
        self.assertEqual(intent.intent, "unknown")

    def test_recurring_training_without_time_defaults_to_midday(self) -> None:
        orchestrator = OrchestratorAgent(enable_agent_llms=False)
        intent = CommandIntent(intent="create_event", title="Тренировка", sessions_per_week=3)
        records = orchestrator._build_event_records(
            intent,
            "Добавь тренировки 3 раза в неделю",
            {"period": "Week"},
        )
        self.assertTrue(all(item["start_time_in_minutes"] % 1440 == 720 for item in records))

    def test_recurring_workout_has_a_clear_confirmation(self) -> None:
        orchestrator = OrchestratorAgent(enable_agent_llms=False)
        intent = CommandIntent(intent="create_event", title="Тренировка", sessions_per_week=3)
        events = orchestrator._build_event_records(
            intent,
            "Добавь тренировки 3 раза в неделю, в районе дня, разбросай по неделе",
            {"period": "Week"},
        )
        answer = orchestrator._format_created_events(events, {"period": "Week"})
        self.assertIn("понедельник 12:00–13:00", answer.lower())
        self.assertIn("среда 12:00–13:00", answer.lower())
        self.assertIn("пятница 12:00–13:00", answer.lower())
        self.assertIn("повторяться в недельном расписании", answer)
        self.assertIn("не дедлайны", answer)

    def test_three_two_hour_workouts_on_monday_wednesday_sunday(self) -> None:
        command = "создай три тренировки по 2 часа в пн ср вск"
        intent, context = OrchestratorAgent._prepare_recurring_intent(command, [])
        records = OrchestratorAgent._build_event_records(intent, context, {"period": "Week"})
        self.assertEqual([item["day_index"] for item in records], [0, 2, 6])
        self.assertEqual(
            [(item["start_time_in_minutes"] % 1440, item["end_time_in_minutes"] % 1440) for item in records],
            [(720, 840)] * 3,
        )

    def test_two_hour_workouts_are_saved_end_to_end_without_llm(self) -> None:
        schedule = database.create_schedule("Тренировки", "Week")
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": "создай три тренировки по 2 часа в пн ср вск",
            "schedule_id": schedule["id"],
            "schedule": schedule,
        })
        self.assertEqual(result["status"], "ok", result)
        self.assertIn("понедельник 12:00–14:00", result["message"])
        self.assertIn("среда 12:00–14:00", result["message"])
        self.assertIn("воскресенье 12:00–14:00", result["message"])
        events = database.get_schedule_items(schedule["id"], "event")
        self.assertEqual([event["day_index"] for event in events], [0, 2, 6])
        self.assertEqual(
            [(event["start_time_in_minutes"] % 1440, event["end_time_in_minutes"] % 1440) for event in events],
            [(720, 840)] * 3,
        )

    def test_daypart_and_relative_time_are_inferred(self) -> None:
        orchestrator = OrchestratorAgent(enable_agent_llms=False)
        intent = CommandIntent(intent="create_event", title="Тренировка", sessions_per_week=1)
        midday = orchestrator._build_event_records(intent, "тренировка в районе обеда", {"period": "Week"})
        later = orchestrator._build_event_records(intent, "тренировка чуть попозже", {"period": "Week"})
        self.assertEqual(midday[0]["start_time_in_minutes"] % 1440, 720)
        self.assertEqual(later[0]["start_time_in_minutes"] % 1440, 780)

    def test_month_confirmation_reports_actual_weekly_frequency(self) -> None:
        orchestrator = OrchestratorAgent(enable_agent_llms=False)
        intent = CommandIntent(intent="create_event", title="Тренировка", sessions_per_week=2)
        events = orchestrator._build_event_records(
            intent, "тренировки 2 раза в неделю днём", {"period": "Month"}
        )
        answer = orchestrator._format_created_events(events, {"period": "Month"})
        self.assertIn("2 занятия в неделю", answer)

    def test_day_schedule_requires_weekly_schedule_for_recurrence(self) -> None:
        schedule = database.create_schedule("Сегодня", "Day")
        orchestrator = OrchestratorAgent(enable_agent_llms=False)
        with self.assertRaisesRegex(ValueError, "расписание на неделю"):
            orchestrator._build_event_records(
                CommandIntent(intent="create_event", title="Тренировка", sessions_per_week=3),
                "тренировки 3 раза в неделю",
                schedule,
            )

    def test_event_batch_is_atomic_when_one_entry_is_invalid(self) -> None:
        schedule = database.create_schedule("Личное", "Week")
        valid = {
            "title": "Тренировка", "day_index": 0,
            "start_time_in_minutes": 720, "end_time_in_minutes": 780,
        }
        invalid = {
            "title": "Тренировка", "day_index": 2,
            "start_time_in_minutes": 720, "end_time_in_minutes": 780,
        }
        with self.assertRaises(ValueError):
            database.add_events(schedule["id"], [valid, invalid])
        self.assertEqual(database.get_schedule_items(schedule["id"], "event"), [])

    def test_task_agent_can_create_approved_events(self) -> None:
        schedule = database.create_schedule("Личное", "Week")
        result = TaskAgent(enable_llm=False).run({
            "action": "create_events",
            "schedule_id": schedule["id"],
            "events": [{
                "title": "Тренировка", "day_index": 0,
                "start_time_in_minutes": 720, "end_time_in_minutes": 780,
            }],
        })
        self.assertTrue(result["success"], result)
        self.assertEqual(result["count"], 1)
        self.assertEqual(result["events"][0]["type"], "event")

    def test_api_permission_error_is_not_treated_as_pending_clarification(self):
        history = [
            {"role": "user", "content": "Добавь 3 тренировки, одну в начале, одну в середине и одну в конце недели"},
            {"role": "assistant", "content": "Не удалось обработать команду через LLM. Проверьте API-ключ, модель и подключение."},
        ]
        self.assertIsNone(OrchestratorAgent._pending_recurring_request(history))

    def test_database_add_events_rejects_overlaps_atomically(self):
        schedule = database.create_schedule("Неделя", "Week")
        database.add_event(schedule["id"], {
            "title": "Лекция", "day_index": 0,
            "start_time_in_minutes": 600, "end_time_in_minutes": 660,
        })
        before = database.get_events(schedule["id"])
        with self.assertRaisesRegex(ValueError, "Ничего не добавлено"):
            database.add_events(schedule["id"], [
                {"title": "Встреча", "day_index": 0,
                 "start_time_in_minutes": 630, "end_time_in_minutes": 690},
                {"title": "Спорт", "day_index": 1,
                 "start_time_in_minutes": 1 * 1440 + 600, "end_time_in_minutes": 1 * 1440 + 660},
            ])
        self.assertEqual(database.get_events(schedule["id"]), before)

    def test_recurring_replacement_conflict_keeps_previous_series_unchanged(self):
        schedule = database.create_schedule("Неделя", "Week")
        database.replace_recurring_events(schedule["id"], "Тренировка", [{
            "title": "Тренировка", "description": "Повторяется каждую неделю",
            "day_index": 0, "start_time_in_minutes": 9 * 60, "end_time_in_minutes": 10 * 60,
        }])
        database.add_event(schedule["id"], {
            "title": "Приём", "day_index": 0,
            "start_time_in_minutes": 10 * 60 + 30, "end_time_in_minutes": 11 * 60 + 30,
        })
        before = database.get_events(schedule["id"])
        with self.assertRaisesRegex(ValueError, "Ничего не изменено"):
            database.replace_recurring_events(schedule["id"], "Тренировка", [{
                "title": "Тренировка", "description": "Повторяется каждую неделю",
                "day_index": 0, "start_time_in_minutes": 10 * 60, "end_time_in_minutes": 11 * 60,
            }])
        self.assertEqual(database.get_events(schedule["id"]), before)

    def test_week_boundary_feedback_proposes_shift_without_creating_events(self):
        schedule = database.create_schedule("Тренировки", "Week")
        database.replace_recurring_events(schedule["id"], "Тренировка", [
            {"title": "Тренировка", "description": "Повторяется каждую неделю", "day_index": day,
             "start_time_in_minutes": day * 1440 + 720, "end_time_in_minutes": day * 1440 + 810,
             "color": "#FB923C"}
            for day in (0, 3, 6)
        ])
        before = database.get_events(schedule["id"])
        history = [
            {"role": "user", "content": "Добавь три тренировки, одну в начале, одну в середине и одну в конце недели"},
            {"role": "assistant", "content": "Добавил «Тренировка»: понедельник, четверг и воскресенье."},
            {"role": "user", "content": "погоди но теперь получается, что я занимаюсь в понедельник и воскресенте, а там неделя зацикливается и получается плохо"},
            {"role": "assistant", "content": "Не удалось обработать команду через LLM. Проверьте API-ключ, модель и подключение."},
        ]
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": "погоди но теперь получается, что я занимаюсь в понедельник и воскресенте, а там неделя зацикливается и получается плохо",
            "schedule_id": schedule["id"],
            "schedule": schedule,
            "chat_history": history,
        })
        self.assertEqual(result["status"], "clarification_required")
        self.assertIn("перенести", result["message"].casefold())
        self.assertIn("субботу", result["message"].casefold())
        self.assertEqual(database.get_events(schedule["id"]), before)

    def test_confirmation_moves_sunday_recurring_session_to_saturday(self):
        schedule = database.create_schedule("Тренировки", "Week")
        original = database.replace_recurring_events(schedule["id"], "Тренировка", [
            {"title": "Тренировка", "description": "Повторяется каждую неделю", "day_index": day,
             "start_time_in_minutes": day * 1440 + 720, "end_time_in_minutes": day * 1440 + 810,
             "color": "#FB923C"}
            for day in (0, 3, 6)
        ])[0]
        history = [{
            "role": "assistant",
            "content": "Да, верно. Подтверди перенос: переместить воскресную часть серии «Тренировка» с воскресенья на субботу?",
        }]
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": "да",
            "schedule_id": schedule["id"],
            "schedule": schedule,
            "chat_history": history,
        })
        self.assertEqual(result["status"], "ok", result)
        events = database.get_events(schedule["id"])
        self.assertEqual([item["day_index"] for item in events], [0, 3, 5])
        moved = next(item for item in events if item["id"] == original[2]["id"])
        self.assertEqual(moved["start_time_in_minutes"], 5 * 1440 + 720)
        self.assertEqual(moved["end_time_in_minutes"], 5 * 1440 + 810)
        self.assertEqual(moved["color"], "#FB923C")


    def test_beginning_middle_end_uses_circular_week_spacing_without_sunday_monday_pair(self):
        schedule = database.create_schedule("Тренировки", "Week")
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": "добавь 3 тренировки, одну в начале, одну в середине и одну в конце недели",
            "schedule_id": schedule["id"],
            "schedule": schedule,
        })
        self.assertEqual(result["status"], "ok", result)
        events = database.get_events(schedule["id"])
        self.assertEqual([item["day_index"] for item in events], [0, 3, 5])
        self.assertNotEqual({item["day_index"] for item in events} & {0, 6}, {0, 6})



if __name__ == "__main__":
    unittest.main()
