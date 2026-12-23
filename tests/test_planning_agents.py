from __future__ import annotations

import unittest

from Application.Agents.ConflictAgent.Agent import ConflictAgent
from Application.Agents.ExplanationAgent.Agent import ExplanationAgent
from Application.Agents.PlannerAgent.Agent import PlannerAgent


class PlanningAgentTests(unittest.TestCase):
    def test_planner_places_task_after_existing_event(self):
        data = {
            "intent": "plan_day",
            "schedule": {"period": "Day"},
            "today": "2026-12-12",
            "current_time_minutes": 9 * 60,
            "tasks": [{
                "id": 1,
                "type": "task",
                "title": "Лабораторная",
                "deadline": "2026-12-12",
                "estimated_duration_minutes": 60,
                "priority": "high",
                "status": "pending",
            }],
            "events": [{
                "id": 2,
                "type": "event",
                "title": "Пара",
                "start_time_in_minutes": 9 * 60,
                "end_time_in_minutes": 10 * 60,
            }],
        }
        result = PlannerAgent(enable_llm=False).run(data)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["assignments"][0]["start_time_in_minutes"], 10 * 60)
        self.assertEqual(result["assignments"][0]["end_time_in_minutes"], 11 * 60)

    def test_conflict_agent_rejects_overlapping_assignment(self):
        result = ConflictAgent(enable_llm=False).run({
            "schedule": {"period": "Day"},
            "items": [{
                "id": 2,
                "type": "event",
                "title": "Пара",
                "start_time_in_minutes": 10 * 60,
                "end_time_in_minutes": 11 * 60,
            }],
            "planner_result": {"assignments": [{
                "task_id": 1,
                "title": "Лабораторная",
                "day_index": 0,
                "start_time_in_minutes": 10 * 60 + 15,
                "end_time_in_minutes": 11 * 60 + 15,
            }]},
        })
        self.assertFalse(result["is_valid"])
        self.assertEqual(result["status"], "conflict")
        self.assertEqual(result["conflicts"][0]["conflicts_with"], "Пара")

    def test_explanation_uses_the_checked_plan(self):
        result = ExplanationAgent(enable_llm=False).run({
            "intent": "plan_day",
            "schedule": {"period": "Day"},
            "planner_result": {"assignments": [{
                "task_id": 1,
                "title": "Лабораторная",
                "day_index": 0,
                "start_time_in_minutes": 9 * 60,
                "end_time_in_minutes": 10 * 60,
            }]},
            "conflict_result": {"is_valid": True, "conflicts": []},
        })
        self.assertEqual(result["status"], "ok")
        self.assertIn("1 дедлайн", result["message"])
        self.assertIn("09:00–10:00", result["message"])


if __name__ == "__main__":
    unittest.main()
