from __future__ import annotations

import unittest

from evaluation.metrics import calculate_metrics, score_case


class LLMEvaluationMetricTests(unittest.TestCase):
    def test_score_case_checks_intent_and_expected_fields(self):
        score = score_case(
            expected_intent="create_task",
            expected_fields={"title": "Сдать отчёт", "estimated_duration_minutes": 60},
            predicted={
                "intent": "create_task",
                "title": "Сдать отчёт",
                "estimated_duration_minutes": 30,
            },
        )
        self.assertFalse(score["passed"])
        self.assertTrue(score["intent_correct"])
        self.assertEqual(score["field_checks"], {
            "title": True,
            "estimated_duration_minutes": False,
        })

    def test_calculates_aggregate_metrics(self):
        metrics = calculate_metrics([
            {
                "intent_correct": True,
                "field_checks": {"title": True, "priority": False},
                "passed": False,
                "latency_ms": 100,
            },
            {
                "intent_correct": True,
                "field_checks": {"task_id": True},
                "passed": True,
                "latency_ms": 300,
            },
        ])
        self.assertEqual(metrics["intent_accuracy_percent"], 100.0)
        self.assertEqual(metrics["expected_field_accuracy_percent"], 66.67)
        self.assertEqual(metrics["exact_case_accuracy_percent"], 50.0)
        self.assertEqual(metrics["mean_latency_ms"], 200.0)

    def test_empty_results_return_zero_metrics(self):
        metrics = calculate_metrics([])
        self.assertEqual(metrics["total_cases"], 0)
        self.assertEqual(metrics["intent_accuracy_percent"], 0.0)


if __name__ == "__main__":
    unittest.main()
