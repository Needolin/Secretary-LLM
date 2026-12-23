from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import patch

from Application.Agents.common.runtime import _extract_token_usage, load_agent_settings
from Application.Database import model_settings
import evaluation.run_benchmark as benchmark
from evaluation.run_benchmark import _aggregate_cases, _load_dataset, _percentile


class BenchmarkEvaluationTests(unittest.TestCase):
    def test_extended_dataset_contains_many_valid_live_scenarios(self):
        dataset = Path(__file__).resolve().parents[1] / "evaluation" / "benchmark_scenarios.json"
        cases = _load_dataset(dataset, None)
        self.assertEqual(len(cases), 210)
        from collections import Counter
        self.assertEqual(Counter(c["category"] for c in cases), {"simple":40,"multi_turn":50,"adversarial":60,"complex":60})
        self.assertTrue(all(c.get("source") for c in cases))
        self.assertGreaterEqual(sum(len(case["turns"]) for case in cases), 150)
        self.assertTrue(any(case.get("category") == "adversarial" for case in cases))
        self.assertTrue(any(case.get("category") == "multi_turn" for case in cases))
        self.assertTrue(all(case.get("setup") is not None for case in cases))

    def test_duplicate_scenario_ids_are_rejected(self):
        import tempfile
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "duplicate.json"
            case = {"id": "same", "turns": [{"command": "hello"}]}
            path.write_text(json.dumps({"cases": [case, case]}), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                _load_dataset(path, None)

    def test_percentiles_use_nearest_rank(self):
        self.assertEqual(_percentile([4, 1, 3, 2], 0.50), 2)
        self.assertEqual(_percentile([4, 1, 3, 2], 0.95), 4)
        self.assertIsNone(_percentile([], 0.95))

    def test_token_usage_normalizes_openai_and_langchain_shapes(self):
        class Response:
            usage_metadata = None
            response_metadata = {"token_usage": {"prompt_tokens": 12, "completion_tokens": 7}}
        self.assertEqual(_extract_token_usage(Response()), {
            "input_tokens": 12, "output_tokens": 7, "total_tokens": 19, "available": True,
        })

    def test_experiment_override_wins_over_ui_and_agent_specific_models(self):
        with patch.dict("os.environ", {
            "CLOUD_API_KEY": "test-key",
            "CLOUD_MODEL": "openai/gpt-5-nano",
            "TASK_MODEL": "deepseek-ai/DeepSeek-V4-Pro",
            "SECRETARY_AGENT_MODEL_PRIORITY": "agent",
            "SECRETARY_EVAL_MODEL": "ai-sage/GigaChat3-10B-A1.8B",
        }, clear=True):
            settings = load_agent_settings("task")
        self.assertEqual(settings.model, "ai-sage/GigaChat3-10B-A1.8B")


    def test_unexecuted_turns_remain_in_tsr_denominator(self):
        cases = [
            {
                "id": "partial", "category": "functional", "passed": False,
                "expected_turn_count": 2,
                "turns": [{"passed": True, "elapsed_seconds": 1.0, "trace_summary": {
                    "token_usage": {"input_tokens": 10, "output_tokens": 5, "model_calls": 1, "calls_with_usage": 1, "complete_usage_calls": 1},
                    "orchestrator_llm_successes": 1, "specialist_llm_successes": 0,
                    "function_calls": [], "fallback_events": 0, "per_agent": {},
                }}],
            },
            {
                "id": "not-run", "category": "adversarial", "passed": False,
                "expected_turn_count": 1, "turns": [],
            },
        ]
        result = _aggregate_cases(cases, model_id="ai-sage/GigaChat3-10B-A1.8B", perplexity=None,
                                  judge_model=None, unit_tests=None,
                                  tsr_sequence={"status": "measured", "prompt_passed": 9, "prompt_total": 12, "tsr_percent": 75.0})
        self.assertEqual(result["primary_metrics"]["TSR_live_prompt_sequence_percent"], 75.0)
        self.assertEqual(result["primary_metrics"]["RSR_live_adversarial_scenario_success_percent"], 0.0)
        self.assertEqual(result["secondary_metrics"]["turn_success_rate_percent"], 33.33)
        self.assertEqual(result["secondary_metrics"]["total_turns"], 3)
        self.assertEqual(result["secondary_metrics"]["observed_turns"], 1)
        self.assertEqual(result["secondary_metrics"]["live_llm_turn_coverage_percent"], 33.33)

    def test_three_primary_metrics_and_model_usage_are_aggregated(self):
        unit = {"utpr_percent": 95.0}
        cases = [
            {
                "id": "a", "category": "functional", "passed": True,
                "turns": [{"passed": True, "elapsed_seconds": 1.0, "trace_summary": {
                    "token_usage": {"input_tokens": 100, "output_tokens": 50, "model_calls": 1, "calls_with_usage": 1, "complete_usage_calls": 1},
                    "orchestrator_llm_successes": 1, "specialist_llm_successes": 1,
                    "function_calls": [{}], "fallback_events": 0,
                    "per_agent": {"task": {"model_calls": 1, "successful_tool_calls": 1, "fallback_events": 0, "input_tokens": 60, "output_tokens": 20, "duration_ms": 100}},
                }}],
            },
            {
                "id": "b", "category": "adversarial", "passed": False,
                "turns": [{"passed": False, "elapsed_seconds": 3.0, "trace_summary": {
                    "token_usage": {"input_tokens": 200, "output_tokens": 80, "model_calls": 1, "calls_with_usage": 1, "complete_usage_calls": 1},
                    "orchestrator_llm_successes": 1, "specialist_llm_successes": 0,
                    "function_calls": [], "fallback_events": 1, "per_agent": {},
                }}],
            },
        ]
        result = _aggregate_cases(cases, model_id="ai-sage/GigaChat3-10B-A1.8B", perplexity=None,
                                  judge_model=None, unit_tests=unit,
                                  tsr_sequence={"status": "measured", "prompt_passed": 12, "prompt_total": 12, "tsr_percent": 100.0})
        self.assertEqual(result["primary_metrics"]["TSR_live_prompt_sequence_percent"], 100.0)
        self.assertEqual(result["primary_metrics"]["RSR_live_adversarial_scenario_success_percent"], 0.0)
        self.assertEqual(result["primary_metrics"]["UTPR_unit_regression_pass_percent"], 95.0)
        self.assertEqual(result["secondary_metrics"]["turn_success_rate_percent"], 50.0)
        self.assertEqual(result["secondary_metrics"]["input_tokens"], 300)
        self.assertEqual(result["secondary_metrics"]["output_tokens"], 130)
        self.assertIsNotNone(result["secondary_metrics"]["known_usage_cost_rub"])

    def test_tsr_sequence_runner_reads_partial_prompt_counts_and_real_trace_usage(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as temp_dir:
            fake_root = Path(temp_dir)
            reports = fake_root / "tests_with_key" / "reports"
            reports.mkdir(parents=True)
            report_path = reports / "prompt_sequence_live.json"
            trace_path = reports / "prompt_sequence_live.jsonl"

            def fake_run(command, **kwargs):
                report_path.write_text(json.dumps({
                    "passed": False,
                    "prompt_passed": 7,
                    "prompt_total": 12,
                    "function_calling_verified": True,
                    "successful_native_calls": {"task": 2},
                    "fallbacks": {"planner": 1},
                }), encoding="utf-8")
                trace_path.write_text("\n".join([
                    json.dumps({"event": "agent.model_response", "agent": "task", "input_count": 100,
                                "output_count": 25, "total_count": 125, "usage_available": True}),
                    json.dumps({"event": "agent.tool_call.completed", "agent": "task", "tool": "execute_task_operation"}),
                ]) + "\n", encoding="utf-8")
                class Result:
                    returncode = 1
                    stdout = "partial sequence"
                    stderr = ""
                return Result()

            with patch.object(benchmark, "ROOT", fake_root), patch.object(benchmark.subprocess, "run", side_effect=fake_run):
                result = benchmark._run_tsr_live_sequence("ai-sage/GigaChat3-10B-A1.8B", timeout=60)

        self.assertEqual(result["status"], "measured")
        self.assertEqual(result["prompt_passed"], 7)
        self.assertEqual(result["tsr_percent"], 58.33)
        self.assertEqual(result["token_usage"]["input_tokens"], 100)
        self.assertEqual(result["token_usage"]["output_tokens"], 25)
        self.assertEqual(result["per_agent"]["task"]["successful_tool_calls"], 1)

    def test_tsr_is_not_measured_without_live_native_function_calling(self):
        cases = [{"id": "one", "category": "functional", "passed": True,
                  "turns": [{"passed": True, "trace_summary": {}}]}]
        result = _aggregate_cases(cases, model_id="ai-sage/GigaChat3-10B-A1.8B", perplexity=None,
                                  judge_model=None, unit_tests=None,
                                  tsr_sequence={"status": "not_measured", "tsr_percent": None,
                                                "function_calling_verified": False})
        self.assertIsNone(result["primary_metrics"]["TSR_live_prompt_sequence_percent"])


if __name__ == "__main__":
    unittest.main()
