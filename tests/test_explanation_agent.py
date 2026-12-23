from __future__ import annotations

import unittest

from Application.Agents.ExplanationAgent.Agent import ExplanationAgent


class ExplanationAgentQualityTests(unittest.TestCase):
    def test_missing_intent_preserves_canonical_message_instead_of_assuming_plan_day(self) -> None:
        result = ExplanationAgent(enable_llm=False).run({
            "status": "ok",
            "message": "Перекрасил 2 события в оранжевый.",
        })
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["message"], "Перекрасил 2 события в оранжевый.")
        self.assertNotIn("дедлайн", result["message"].casefold())

    def test_recolor_events_explanation_does_not_fall_through_to_deadline_planning(self) -> None:
        result = ExplanationAgent(enable_llm=False).run({
            "intent": "recolor_events",
            "operation_result": {
                "success": True,
                "updated_count": 2,
                "events": [{"id": 1}, {"id": 2}],
            },
            "scope": "учёба",
            "scope_mode": "related",
            "color": "#FB923C",
        })
        self.assertEqual(result["status"], "ok")
        self.assertIn("2 события", result["message"])
        self.assertIn("по теме «учёба»", result["message"].casefold())
        self.assertIn("оранжевый", result["message"])
        self.assertNotIn("дедлайн", result["message"].casefold())

    def test_recolor_all_events_explanation_is_explicit(self) -> None:
        result = ExplanationAgent(enable_llm=False).run({
            "intent": "recolor_events",
            "operation_result": {"success": True, "updated_count": 3, "events": [{}, {}, {}]},
            "scope": None,
            "scope_mode": "all",
            "color": "#FB923C",
        })
        self.assertEqual(result["status"], "ok")
        self.assertIn("3 события", result["message"])
        self.assertNotIn("дедлайн", result["message"].casefold())

    def test_rewrite_keeps_all_numbers_and_times(self) -> None:
        canonical = "Добавил «Тренировка»: понедельник 12:00–13:00; среда 12:00–13:00."
        good = "Тренировки добавлены: понедельник и среда, с 12:00 до 13:00."
        self.assertTrue(ExplanationAgent._is_sane_rewrite(good, canonical))

    def test_rejects_new_numbers(self) -> None:
        canonical = "Занято 2 часа."
        candidate = "Занято 2 часа из 8 возможных."
        self.assertFalse(ExplanationAgent._is_sane_rewrite(candidate, canonical))

    def test_rejects_long_or_non_russian_answer(self) -> None:
        self.assertFalse(ExplanationAgent._is_sane_rewrite("Here is the final result.", "Результат готов."))
        self.assertFalse(ExplanationAgent._is_sane_rewrite("Слово " * 100, "Коротко."))

    def test_rejects_added_weekday_or_ai_boilerplate(self) -> None:
        canonical = "Добавил тренировку: понедельник 12:00–13:00."
        self.assertFalse(ExplanationAgent._is_sane_rewrite("Добавил тренировку: вторник 12:00–13:00.", canonical))
        self.assertFalse(ExplanationAgent._is_sane_rewrite("Добавил тренировку: понедельник и вторник 12:00–13:00.", canonical))
        self.assertFalse(ExplanationAgent._is_sane_rewrite("Как языковая модель, я добавил тренировку на понедельник 12:00–13:00.", canonical))

    def test_rejects_changed_quoted_item_title(self) -> None:
        canonical = "Добавил событие «Тренировка»: понедельник 12:00–13:00."
        candidate = "Добавил событие «Йога»: понедельник 12:00–13:00."
        self.assertFalse(ExplanationAgent._is_sane_rewrite(candidate, canonical))


if __name__ == "__main__":
    unittest.main()
