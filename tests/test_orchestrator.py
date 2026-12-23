from __future__ import annotations

import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from Application.Agents.OrchestratorAgent.Agent import CommandIntent, OrchestratorAgent
from Application.Database import database


class FakeParser:
    def __init__(self, result: CommandIntent) -> None:
        self.result = result

    def invoke(self, messages):
        return self.result


class FakeGraph:
    def __init__(self, orchestrator: OrchestratorAgent) -> None:
        self.orchestrator = orchestrator

    def invoke(self, state: dict) -> dict:
        parsed = self.orchestrator._intent_parser.result
        state = {**state, "intent": parsed}
        state["agent_results"] = [{"step": "intent_recognition", "intent": parsed.intent}]

        def apply(update: dict) -> None:
            if "agent_results" in update:
                state["agent_results"].extend(update.pop("agent_results"))
            state.update(update)

        if parsed.intent in self.orchestrator.TASK_INTENTS:
            apply(self.orchestrator._run_task_operation(state))
            return state
        if parsed.intent in self.orchestrator.PLANNING_INTENTS:
            apply(self.orchestrator._get_schedule_items(state))
            if state.get("task_result", {}).get("success"):
                apply(self.orchestrator._run_planner(state))
                apply(self.orchestrator._run_conflict(state))
                apply(self.orchestrator._run_explanation(state))
                apply(self.orchestrator._finish_planning(state))
            else:
                apply(self.orchestrator._finish_without_agent(state))
            return state
        apply(self.orchestrator._finish_without_agent(state))
        return state


class OrchestratorGraphTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_file = Path(self.temp_dir.name) / "schedules.json"
        self.file_patch = patch.object(database, "SCHEDULES_FILE", self.data_file)
        self.file_patch.start()
        database.ensure_data_file()
        self.schedule_id = database.create_schedule("Учёба", "Week")["id"]

    def tearDown(self) -> None:
        self.file_patch.stop()
        self.temp_dir.cleanup()

    def make_orchestrator(self, intent: CommandIntent) -> OrchestratorAgent:
        orchestrator = OrchestratorAgent(enable_agent_llms=False)
        orchestrator._intent_parser = FakeParser(intent)
        orchestrator._graph = FakeGraph(orchestrator)
        return orchestrator

    def test_create_task_routes_to_task_agent(self) -> None:
        orchestrator = self.make_orchestrator(CommandIntent(
            intent="create_task",
            title="Подготовить лабораторную",
            description="Сделать отчёт",
            deadline="2026-11-15",
            priority="high",
        ))

        result = orchestrator.run({
            "command": "Добавь подготовку к лабораторной",
            "schedule_id": self.schedule_id,
        })

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["agents_called"], ["TaskAgent"])
        tasks = database.get_all_tasks(self.schedule_id)
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["title"], "Подготовить лабораторную")
        self.assertEqual(tasks[0]["priority"], "high")

    def test_plan_day_dispatches_to_all_agents_in_order(self) -> None:
        database.create_task(self.schedule_id, {"title": "Лабораторная", "priority": "high"})
        orchestrator = self.make_orchestrator(CommandIntent(intent="plan_day"))

        result = orchestrator.run({
            "command": "Распланируй мой день",
            "schedule_id": self.schedule_id,
            "schedule": {"id": self.schedule_id, "name": "Учёба", "period": "Week"},
        })

        self.assertEqual(result["status"], "needs_input")
        self.assertEqual(
            result["agents_called"],
            ["TaskAgent", "PlannerAgent", "ConflictAgent", "ExplanationAgent"],
        )
        self.assertIn("длительность", result["message"])

    def test_delete_requires_confirmation(self) -> None:
        task = database.create_task(self.schedule_id, {"title": "Удалить меня"})
        orchestrator = self.make_orchestrator(CommandIntent(
            intent="delete_task",
            task_id=task["id"],
        ))

        result = orchestrator.run({
            "command": f"Удали задачу {task['id']}",
            "schedule_id": self.schedule_id,
        })

        self.assertEqual(result["status"], "confirmation_required")
        self.assertEqual(database.get_all_tasks(self.schedule_id)[0]["id"], task["id"])
        self.assertEqual(result["agents_called"], [])

    def test_duration_is_not_silently_dropped(self) -> None:
        orchestrator = self.make_orchestrator(CommandIntent(
            intent="create_task",
            title="Подготовка к экзамену",
            estimated_duration_minutes=120,
        ))

        result = orchestrator.run({
            "command": "Добавь подготовку к экзамену на два часа",
            "schedule_id": self.schedule_id,
        })

        self.assertEqual(result["status"], "ok")
        tasks = database.get_all_tasks(self.schedule_id)
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0]["estimated_duration_minutes"], 120)

    def test_recolor_all_events_related_to_education_routes_without_orchestrator_llm(self) -> None:
        study = database.add_event(self.schedule_id, {
            "title": "Учёба", "description": "Подготовка к занятиям",
            "start_time_in_minutes": 16 * 60, "end_time_in_minutes": 18 * 60,
        })
        other = database.add_event(self.schedule_id, {
            "title": "Прогулка с друзьями", "start_time_in_minutes": 600, "end_time_in_minutes": 720,
        })
        orchestrator = OrchestratorAgent(enable_agent_llms=False)
        result = orchestrator.run({
            "command": "перекрась все события связаннные с учёбой в оранжевый",
            "schedule_id": self.schedule_id,
        })
        self.assertEqual(result["status"], "ok", result)
        stored = {item["id"]: item for item in database.get_events(self.schedule_id)}
        self.assertEqual(stored[study["id"]]["color"], "#FB923C")
        self.assertNotEqual(stored[other["id"]]["color"], "#FB923C")
        self.assertEqual(result["intent"]["intent"], "recolor_events")
        self.assertIn("1 событие", result["message"])
        self.assertNotIn("дедлайн", result["message"].casefold())
        self.assertNotIn("PlannerAgent", result["agents_called"])

    def test_recolor_typo_in_related_scope_does_not_widen_to_all_events(self) -> None:
        study = database.add_event(self.schedule_id, {
            "title": "Учёба", "description": "Подготовка к занятиям",
            "start_time_in_minutes": 16 * 60, "end_time_in_minutes": 18 * 60,
        })
        other = database.add_event(self.schedule_id, {
            "title": "Прогулка с друзьями", "description": "Отдых",
            "start_time_in_minutes": 600, "end_time_in_minutes": 720,
        })
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": "перекрась все события связнные с учёбой в оранжевый",
            "schedule_id": self.schedule_id,
        })
        self.assertEqual(result["status"], "ok", result)
        stored = {item["id"]: item for item in database.get_events(self.schedule_id)}
        self.assertEqual(stored[study["id"]]["color"], "#FB923C")
        self.assertNotEqual(stored[other["id"]]["color"], "#FB923C")
        self.assertEqual(result["intent"]["scope_mode"], "related")
        self.assertIn("по теме «учебой»", result["message"].casefold())
        self.assertNotIn("дедлайн", result["message"].casefold())

    def test_recolor_quoted_title_uses_exact_title_match(self) -> None:
        exact = database.add_event(self.schedule_id, {
            "title": "Учёба", "description": "Подготовка к занятиям",
            "start_time_in_minutes": 16 * 60, "end_time_in_minutes": 18 * 60,
        })
        related_only = database.add_event(self.schedule_id, {
            "title": "Домашняя работа", "description": "Подготовка к учёбе",
            "start_time_in_minutes": 600, "end_time_in_minutes": 660,
        })
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": 'перекрась все события с названием "учёба" в оранжевый',
            "schedule_id": self.schedule_id,
        })
        self.assertEqual(result["status"], "ok", result)
        stored = {item["id"]: item for item in database.get_events(self.schedule_id)}
        self.assertEqual(stored[exact["id"]]["color"], "#FB923C")
        self.assertNotEqual(stored[related_only["id"]]["color"], "#FB923C")
        self.assertEqual(result["intent"]["scope_mode"], "title_exact")
        self.assertIn("с названием «учёба»", result["message"].casefold())
        self.assertNotIn("дедлайн", result["message"].casefold())

    def test_unsupported_recolor_qualifier_never_defaults_to_all_events(self) -> None:
        first = database.add_event(self.schedule_id, {
            "title": "Лекция", "start_time_in_minutes": 600, "end_time_in_minutes": 660,
        })
        second = database.add_event(self.schedule_id, {
            "title": "Тренировка", "start_time_in_minutes": 720, "end_time_in_minutes": 780,
        })
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": "перекрась все события похожие на учёбу в оранжевый",
            "schedule_id": self.schedule_id,
        })
        self.assertEqual(result["status"], "clarification_required")
        colors = {item["id"]: item["color"] for item in database.get_events(self.schedule_id)}
        self.assertEqual(colors[first["id"]], first["color"])
        self.assertEqual(colors[second["id"]], second["color"])

    def test_recolor_without_color_requests_clarification_not_planning(self) -> None:
        event = database.add_event(self.schedule_id, {
            "title": "Учёба", "start_time_in_minutes": 600, "end_time_in_minutes": 660,
        })
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": "перекрась все события связанные с учёбой",
            "schedule_id": self.schedule_id,
        })
        self.assertEqual(result["status"], "clarification_required")
        self.assertIn("какой цвет", result["message"].casefold())
        self.assertEqual(database.get_events(self.schedule_id)[0]["color"], event["color"])

    def test_recolor_all_events_without_scope_changes_all_events(self) -> None:
        first = database.add_event(self.schedule_id, {
            "title": "Лекция", "start_time_in_minutes": 600, "end_time_in_minutes": 660,
        })
        second = database.add_event(self.schedule_id, {
            "title": "Тренировка", "start_time_in_minutes": 720, "end_time_in_minutes": 780,
        })
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": "перекрась все события в оранжевый", "schedule_id": self.schedule_id,
        })
        self.assertEqual(result["status"], "ok", result)
        colors = {item["id"]: item["color"] for item in database.get_events(self.schedule_id)}
        self.assertEqual(colors[first["id"]], "#FB923C")
        self.assertEqual(colors[second["id"]], "#FB923C")

    def test_unknown_recolor_scope_requests_clarification_without_mutation(self) -> None:
        event = database.add_event(self.schedule_id, {
            "title": "Лекция", "start_time_in_minutes": 600, "end_time_in_minutes": 660,
        })
        result = OrchestratorAgent(enable_agent_llms=False).run({
            "command": "перекрась события в оранжевый", "schedule_id": self.schedule_id,
        })
        self.assertEqual(result["status"], "clarification_required")
        stored = database.get_events(self.schedule_id)[0]
        self.assertEqual(stored["color"], event["color"])

    def test_balanced_rebalance_uses_all_specialist_agents_and_preserves_existing_events(self) -> None:
        created = []
        for start in (9 * 60, 11 * 60, 14 * 60):
            created.append(database.add_event(self.schedule_id, {
                "title": "Учёба", "description": "Подготовка", "color": "#A78BFA",
                "start_time_in_minutes": start, "end_time_in_minutes": start + 60,
            }))

        orchestrator = OrchestratorAgent(enable_agent_llms=False)
        result = orchestrator._execute_balanced_load_rebalance(
            schedule_id=self.schedule_id,
            command="Распредели занятия по разным дням",
            schedule_meta={"period": "Week"},
            version_context={},
        )

        self.assertEqual(result["status"], "ok", result)
        self.assertEqual(result["task_result"]["moved_count"], 2)
        self.assertEqual(
            {item["agent"] for item in result["agent_results"]},
            {"TaskAgent", "PlannerAgent", "ConflictAgent", "ExplanationAgent"},
        )
        stored = {item["id"]: item for item in database.get_events(self.schedule_id)}
        self.assertEqual(len(stored), 3)
        self.assertEqual(len({item["start_time_in_minutes"] // 1440 for item in stored.values()}), 3)
        for original in created:
            changed = stored[original["id"]]
            self.assertEqual(changed["title"], original["title"])
            self.assertEqual(changed["color"], original["color"])
            self.assertEqual(
                changed["end_time_in_minutes"] - changed["start_time_in_minutes"], 60
            )

    def test_create_event_and_report_count_runs_post_write_read(self) -> None:
        database.add_event(self.schedule_id, {
            "title": "Лекция", "start_time_in_minutes": 600, "end_time_in_minutes": 660,
        })
        events = [{
            "title": "Тренировка", "description": "",
            "day_index": 1, "start_time_in_minutes": 1 * 1440 + 720,
            "end_time_in_minutes": 1 * 1440 + 780,
        }]
        result = OrchestratorAgent(enable_agent_llms=False)._execute_event_batch(
            events=events,
            command="Создай тренировку и скажи сколько потом стало событий",
            schedule_id=self.schedule_id,
            schedule_meta={"period": "Week"},
            intent={"intent": "create_event"},
            report_event_count=True,
        )
        self.assertEqual(result["status"], "ok", result)
        self.assertIn("До добавления было 1 событие", result["message"])
        self.assertIn("после добавления стало 2", result["message"])
        self.assertIn("read_after_event_write", [item.get("action") for item in result["agent_results"]])

    def test_retryable_errors_are_only_transient_connection_failures(self) -> None:
        transient = TimeoutError("LLM request timed out")
        forbidden = PermissionError("403 forbidden")
        self.assertTrue(OrchestratorAgent._is_retryable_llm_error(transient))
        self.assertFalse(OrchestratorAgent._is_retryable_llm_error(forbidden))
        self.assertFalse(OrchestratorAgent._is_retryable_llm_error(RuntimeError("missing api key")))

    def test_training_creation_asks_for_duration_then_weekday_instead_of_guessing(self) -> None:
        intent = CommandIntent(intent="create_event", title="Тренировка")
        with self.assertRaisesRegex(ValueError, "Сколько времени будет длиться"):
            OrchestratorAgent._build_event_records(
                intent, "Создай событие тренировки в 12 дня", {"period": "Week"}
            )
        with self.assertRaisesRegex(ValueError, "На какой день"):
            OrchestratorAgent._build_event_records(
                intent, "Создай событие тренировки в 12 дня на 90 минут", {"period": "Week"}
            )
        self.assertTrue(OrchestratorAgent._requests_event_count(
            "Создай событие тренировки в 12 дня и скажи сколько потом стало событий"
        ))

    def test_context_json_serializer_handles_unicode_and_non_json_values(self) -> None:
        value = {"событие": "Тренировка", "updated_at": datetime(2026, 12, 13, 22, 0)}
        serialized = OrchestratorAgent._serialize_context_json(value, 2000)
        self.assertIn("Тренировка", serialized)
        self.assertIn("2026-12-13", serialized)

    def test_training_duration_followup_completes_pending_request_without_llm(self) -> None:
        original = (
            "Создай событие тренировки в четверг в 13:00 и скажи, "
            "сколько событий станет после добавления."
        )
        orchestrator = OrchestratorAgent(enable_agent_llms=False)
        schedule_meta = {"id": self.schedule_id, "period": "Week"}

        first = orchestrator.run({
            "command": original,
            "schedule_id": self.schedule_id,
            "schedule": schedule_meta,
        })
        self.assertEqual(first["status"], "clarification_required", first)
        self.assertIn("Сколько времени будет длиться тренировка", first["message"])
        self.assertEqual(database.get_events(self.schedule_id), [])

        followup = orchestrator.run({
            "command": "Полтора часа.",
            "schedule_id": self.schedule_id,
            "schedule": schedule_meta,
            "memory_context": {"working_state": {
                "original_command": original,
                "last_question": first["message"],
                "intent": {"intent": "create_event"},
            }},
        })

        self.assertEqual(followup["status"], "ok", followup)
        events = database.get_events(self.schedule_id)
        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual(event["title"], "Тренировка")
        self.assertEqual(event["day_index"], 3)
        self.assertEqual(event["start_time_in_minutes"], 3 * 1440 + 13 * 60)
        self.assertEqual(event["end_time_in_minutes"], 3 * 1440 + 14 * 60 + 30)
        self.assertIn("До добавления было 0 событий", followup["message"])
        self.assertIn("после добавления стало 1", followup["message"])
        self.assertNotIn("LLM", str(followup.get("agents_called", [])))

    def test_cloud_403_is_reported_as_model_access_problem(self) -> None:
        class PermissionDenied(Exception):
            status_code = 403

        orchestrator = OrchestratorAgent(enable_agent_llms=False)
        with patch.object(orchestrator, "_get_graph", side_effect=PermissionDenied("forbidden")):
            result = orchestrator.run({"command": "Расскажи, что сейчас в расписании", "schedule_id": self.schedule_id})
        self.assertEqual(result["status"], "provider_access_error")
        self.assertIn("HTTP 403", result["message"])
        self.assertIn("разрешена для вашего API-ключа", result["message"])



if __name__ == "__main__":
    unittest.main()
