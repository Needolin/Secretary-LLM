from __future__ import annotations

from typing import Any


def score_case(
    *,
    expected_intent: str,
    expected_fields: dict[str, Any],
    predicted: dict[str, Any],
) -> dict[str, Any]:
    field_checks = {
        field: predicted.get(field) == expected_value
        for field, expected_value in expected_fields.items()
    }
    intent_correct = predicted.get("intent") == expected_intent
    return {
        "intent_correct": intent_correct,
        "field_checks": field_checks,
        "passed": intent_correct and all(field_checks.values()),
    }


def calculate_metrics(results: list[dict[str, Any]]) -> dict[str, float | int]:
    total_cases = len(results)
    if total_cases == 0:
        return {
            "total_cases": 0,
            "intent_accuracy_percent": 0.0,
            "expected_field_accuracy_percent": 0.0,
            "exact_case_accuracy_percent": 0.0,
            "mean_latency_ms": 0.0,
        }

    correct_intents = sum(bool(row.get("intent_correct")) for row in results)
    field_checks = [
        matched
        for row in results
        for matched in (row.get("field_checks") or {}).values()
    ]
    correct_fields = sum(bool(value) for value in field_checks)
    exact_cases = sum(bool(row.get("passed")) for row in results)
    latencies = [float(row.get("latency_ms", 0.0)) for row in results]

    return {
        "total_cases": total_cases,
        "intent_accuracy_percent": round(100 * correct_intents / total_cases, 2),
        "expected_field_accuracy_percent": round(
            100 * correct_fields / len(field_checks), 2
        ) if field_checks else 0.0,
        "exact_case_accuracy_percent": round(100 * exact_cases / total_cases, 2),
        "mean_latency_ms": round(sum(latencies) / len(latencies), 2),
    }
