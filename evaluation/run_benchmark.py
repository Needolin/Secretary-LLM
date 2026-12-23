from __future__ import annotations

"""Run the extended 420-case live multi-agent benchmark against Cloud.ru models.

Examples:
  python evaluation/run_benchmark.py                 # interactive choice (one of 5)
  python evaluation/run_benchmark.py --model 2       # GPT-OSS (menu index)
  python evaluation/run_benchmark.py --all-models --limit 10
  python evaluation/run_benchmark.py --model GigaChat/GigaChat-4-37B-A3 --judge-model GigaChat/GigaChat-4-708B-A41
"""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Application.Database.model_settings import DEFAULT_MODEL_ID, MODEL_BY_ID, MODEL_OPTIONS, canonicalize_model_id
from tests_with_key.run_live_adversarial import _run_case, _safe_text, _trace_summary

DEFAULT_DATASET = ROOT / "evaluation" / "benchmark_extended_v4.json"
REPORTS = ROOT / "evaluation" / "reports"


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env", override=False)
    except ImportError:
        pass


def _model_arg(raw: str) -> str:
    raw = str(raw).strip()
    if raw.isdigit():
        index = int(raw) - 1
        if 0 <= index < len(MODEL_OPTIONS):
            return str(MODEL_OPTIONS[index]["id"])
    canonical = canonicalize_model_id(raw)
    if canonical not in MODEL_BY_ID:
        raise argparse.ArgumentTypeError(
            "Неизвестная модель. Используй номер 1–5 или точный ID из меню моделей."
        )
    return canonical


def _select_models(args: argparse.Namespace) -> list[str]:
    if args.all_models:
        return [str(item["id"]) for item in MODEL_OPTIONS]
    if args.model:
        return [args.model]
    if sys.stdin.isatty():
        print("\nВыбери одну из пяти LLM для benchmark-прогона:\n")
        for index, option in enumerate(MODEL_OPTIONS, 1):
            print(
                f"  {index}. {option['name']} — ввод {option['input_price']}/1M, "
                f"вывод {option['output_price']}/1M"
            )
        while True:
            answer = input("Номер модели [1–5]: ").strip()
            try:
                selected = _model_arg(answer)
                break
            except argparse.ArgumentTypeError as exc:
                print(exc)
        print(f"Выбрана: {MODEL_BY_ID[selected]['name']}\n")
        return [selected]
    print(
        f"Интерактивного ввода нет; используется модель по умолчанию: "
        f"{MODEL_BY_ID[DEFAULT_MODEL_ID]['name']}. Укажи --model для явного выбора."
    )
    return [DEFAULT_MODEL_ID]


def _load_dataset(path: Path, limit: int | None) -> list[dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Не удалось загрузить датасет {path}: {exc}") from exc
    cases = payload.get("cases") if isinstance(payload, dict) else None
    if not isinstance(cases, list) or not cases:
        raise RuntimeError("Benchmark JSON должен содержать непустой массив cases.")
    ids: set[str] = set()
    for index, case in enumerate(cases):
        if not isinstance(case, dict) or not isinstance(case.get("id"), str):
            raise RuntimeError(f"Сценарий #{index + 1} не содержит строковый id.")
        if case["id"] in ids:
            raise RuntimeError(f"Повторяющийся ID сценария: {case['id']}")
        ids.add(case["id"])
        turns = case.get("turns")
        if not isinstance(turns, list) or not turns or any(not isinstance(turn.get("command"), str) for turn in turns):
            raise RuntimeError(f"Сценарий {case['id']} должен содержать непустой turns с command.")
    return cases[:limit] if limit else cases


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = max(0, min(len(ordered) - 1, math.ceil(percentile * len(ordered)) - 1))
    return round(ordered[position], 3)


def _run_unit_tests(timeout: int) -> dict[str, Any]:
    command = [sys.executable, "-u", str(ROOT / "tests_with_key" / "run_tests.py")]
    started = time.perf_counter()
    json_path = ROOT / "tests_with_key" / "reports" / "latest_report.json"
    try:
        # Never allow a stale report from a previous run to define the current UTPR.
        json_path.unlink(missing_ok=True)
        proc = subprocess.run(
            command, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=timeout,
        )
        if json_path.exists():
            data = json.loads(json_path.read_text(encoding="utf-8"))
            summary = data.get("summary", {})
            ran = int(summary.get("tests_run", 0))
            passed = int(summary.get("passed", 0))
            skipped = int(summary.get("skipped", 0))
            failed = int(summary.get("failures", 0))
            errors = int(summary.get("errors", 0))
            denominator = max(0, ran - skipped)
            metric = round(100 * passed / denominator, 2) if denominator else None
            return {
                "status": "measured" if denominator else "not_measured",
                "tests_run": ran, "passed": passed, "failed": failed, "errors": errors,
                "skipped": skipped, "denominator_excluding_skips": denominator,
                "utpr_percent": metric,
                "duration_seconds": round(time.perf_counter() - started, 3),
                "exit_code": proc.returncode,
                "log_tail": (proc.stdout + "\n" + proc.stderr)[-5000:],
                "definition": "passed / (tests_run - skipped) * 100; skipped cases are reported separately and excluded from the denominator.",
            }
        return {
            "status": "not_measured", "utpr_percent": None, "exit_code": proc.returncode,
            "duration_seconds": round(time.perf_counter() - started, 3),
            "reason": "Тестовый runner не создал latest_report.json.",
            "log_tail": (proc.stdout + "\n" + proc.stderr)[-5000:],
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "status": "timeout", "utpr_percent": None,
            "duration_seconds": round(time.perf_counter() - started, 3),
            "reason": f"Unit/regression suite превысил timeout={timeout}s.",
            "log_tail": _safe_text(exc.stdout or "")[-3000:],
        }
    except Exception as exc:
        return {
            "status": "error", "utpr_percent": None,
            "reason": _safe_text(f"{type(exc).__name__}: {exc}"),
            "duration_seconds": round(time.perf_counter() - started, 3),
        }


def _aggregate_cases(cases: list[dict[str, Any]], *, model_id: str, perplexity: dict[str, Any] | None,
                     judge_model: str | None, unit_tests: dict[str, Any] | None,
                     tsr_sequence: dict[str, Any] | None = None) -> dict[str, Any]:
    turns = [turn for case in cases for turn in case.get("turns", [])]
    adversarial_cases = [case for case in cases if case.get("category") == "adversarial" or "adversarial" in case.get("tags", [])]
    passed_adversarial = sum(bool(case.get("passed")) for case in adversarial_cases)
    total_turns = sum(int(case.get("expected_turn_count", len(case.get("turns", [])))) for case in cases)
    passed_turns = sum(bool(turn.get("passed")) for turn in turns)
    live_llm_turns = sum(
        1 for turn in turns
        if int((turn.get("trace_summary") or {}).get("orchestrator_llm_successes", 0) or 0)
        + int((turn.get("trace_summary") or {}).get("specialist_llm_successes", 0) or 0) > 0
    )
    passed_cases = sum(bool(case.get("passed")) for case in cases)
    latencies = [float(turn.get("elapsed_seconds", 0)) * 1000 for turn in turns if turn.get("elapsed_seconds") is not None]

    tokens_in = tokens_out = 0
    input_seen = output_seen = usage_calls = complete_calls = model_calls = 0
    per_agent: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "model_calls": 0, "successful_tool_calls": 0, "fallback_events": 0,
        "input_tokens": 0, "output_tokens": 0, "input_usage_calls": 0,
        "output_usage_calls": 0, "complete_usage_calls": 0,
        "calls_with_usage": 0, "models_observed": set(), "latencies_ms": [],
    })
    all_function_calls = 0
    fallback_events = 0
    llm_successes = 0
    for case in cases:
        for turn in case.get("turns", []):
            trace = turn.get("trace_summary") or {}
            usage = trace.get("token_usage") or {}
            model_calls += int(usage.get("model_calls", 0) or 0)
            usage_calls += int(usage.get("calls_with_usage", 0) or 0)
            complete_calls += int(usage.get("complete_usage_calls", 0) or 0)
            inp = usage.get("input_tokens")
            out = usage.get("output_tokens")
            if inp is not None:
                tokens_in += int(inp); input_seen += 1
            if out is not None:
                tokens_out += int(out); output_seen += 1
            all_function_calls += len(trace.get("function_calls", []))
            fallback_events += int(trace.get("fallback_events", 0) or 0)
            llm_successes += int(trace.get("orchestrator_llm_successes", 0) or 0) + int(trace.get("specialist_llm_successes", 0) or 0)
            for agent_name, metrics in (trace.get("per_agent") or {}).items():
                own = per_agent[agent_name]
                own["model_calls"] += int(metrics.get("model_calls", 0) or 0)
                own["successful_tool_calls"] += int(metrics.get("successful_tool_calls", 0) or 0)
                own["fallback_events"] += int(metrics.get("fallback_events", 0) or 0)
                own["complete_usage_calls"] += int(metrics.get("complete_usage_calls", 0) or 0)
                own["calls_with_usage"] += int(metrics.get("calls_with_usage", 0) or 0)
                own["models_observed"].update(metrics.get("models_observed", []))
                if metrics.get("input_tokens") is not None:
                    own["input_tokens"] += int(metrics["input_tokens"]); own["input_usage_calls"] += 1
                if metrics.get("output_tokens") is not None:
                    own["output_tokens"] += int(metrics["output_tokens"]); own["output_usage_calls"] += 1
                if metrics.get("duration_ms") is not None:
                    own["latencies_ms"].append(float(metrics["duration_ms"]))

    option = MODEL_BY_ID[model_id]
    input_price = float(option.get("input_price_value", 0))
    output_price = float(option.get("output_price_value", 0))
    known_cost = tokens_in * input_price / 1_000_000 + tokens_out * output_price / 1_000_000
    usage_coverage = (complete_calls / model_calls * 100) if model_calls else 0.0
    tsr_usage = (tsr_sequence or {}).get("token_usage") or {}
    tsr_input = tsr_usage.get("input_tokens")
    tsr_output = tsr_usage.get("output_tokens")
    tsr_cost = None
    if tsr_input is not None or tsr_output is not None:
        tsr_cost = (int(tsr_input or 0) * input_price + int(tsr_output or 0) * output_price) / 1_000_000
    probe_input = (perplexity or {}).get("input_tokens")
    probe_output = (perplexity or {}).get("output_tokens")
    probe_cost = None
    if probe_input is not None or probe_output is not None:
        probe_cost = (
            (int(probe_input or 0) * input_price)
            + (int(probe_output or 0) * output_price)
        ) / 1_000_000

    judge_attempts = [case.get("judge") for case in cases if isinstance(case.get("judge"), dict)]
    judge_verdicts = [item for item in judge_attempts if item.get("semantic_score") is not None]
    judge_passed = sum(bool(item.get("semantic_pass")) for item in judge_verdicts)
    judge_avg = round(sum(float(item.get("semantic_score", 0)) for item in judge_verdicts) / len(judge_verdicts), 2) if judge_verdicts else None
    judge_usage_records = [item.get("token_usage") or {} for item in judge_verdicts]
    judge_in_seen = any(item.get("input_tokens") is not None for item in judge_usage_records)
    judge_out_seen = any(item.get("output_tokens") is not None for item in judge_usage_records)
    judge_usage_calls = sum(item.get("input_tokens") is not None or item.get("output_tokens") is not None for item in judge_usage_records)
    judge_in = sum(int((item.get("input_tokens") or 0)) for item in judge_usage_records)
    judge_out = sum(int((item.get("output_tokens") or 0)) for item in judge_usage_records)
    judge_option = MODEL_BY_ID.get(judge_model) if judge_model else None
    judge_cost = None
    if judge_option and (judge_in_seen or judge_out_seen):
        judge_cost = (
            judge_in * float(judge_option.get("input_price_value", 0))
            + judge_out * float(judge_option.get("output_price_value", 0))
        ) / 1_000_000

    for agent_name, item in per_agent.items():
        lat = item.pop("latencies_ms")
        item["mean_latency_ms"] = round(statistics.mean(lat), 2) if lat else None
        item["p50_latency_ms"] = _percentile(lat, 0.50)
        item["p95_latency_ms"] = _percentile(lat, 0.95)
        item["input_tokens"] = item["input_tokens"] if item["input_usage_calls"] else None
        item["output_tokens"] = item["output_tokens"] if item["output_usage_calls"] else None
        item["usage_coverage_percent"] = round(100 * item["complete_usage_calls"] / item["model_calls"], 2) if item["model_calls"] else 0.0
        item["known_usage_cost_rub"] = round(
            (int(item["input_tokens"] or 0) * input_price + int(item["output_tokens"] or 0) * output_price) / 1_000_000,
            6,
        ) if item["input_tokens"] is not None or item["output_tokens"] is not None else None
        item["models_observed"] = sorted(item["models_observed"])
        item.pop("input_usage_calls", None)
        item.pop("output_usage_calls", None)
        item.pop("complete_usage_calls", None)
        item.pop("calls_with_usage", None)

    def rate(n, d):
        return round(n * 100 / d, 2) if d else None

    categories = {}
    for category in sorted({str(c.get("category", "uncategorized")) for c in cases}):
        group = [c for c in cases if str(c.get("category", "uncategorized")) == category]
        categories[category] = {
            "total": len(group), "passed": sum(bool(c.get("passed")) for c in group),
            "executed": sum(not c.get("not_run") for c in group),
            "success_percent": rate(sum(bool(c.get("passed")) for c in group), len(group)),
        }
    valid = [c for c in cases if c not in adversarial_cases]
    state_den = sum(int(c.get("expected_state_checks", len(c.get("state_checks", [])))) for c in cases)
    state_pass = sum(bool(check.get("passed")) for c in cases for check in c.get("state_checks", []))
    all_executed = bool(cases) and not any(c.get("not_run") or c.get("infrastructure_error") or c.get("runner_error") for c in cases)
    provider_error_count = sum(len(t.get("trace_summary", {}).get("provider_errors", [])) for t in turns)
    fully_metered = all_executed and provider_error_count == 0 and model_calls > 0 and complete_calls == model_calls and len(turns) == total_turns
    # Successful scenario equivalents per ruble, at listed PAYG rates before any bonuses.
    cqe = round(passed_cases / known_cost, 6) if fully_metered and known_cost > 0 else None
    cqe_note = ("valid" if cqe is not None else "zero_tariff" if fully_metered and known_cost == 0 else "incomplete_run_or_usage")
    return {
        "model_id": model_id,
        "model_name": option["name"],
        "pricing_rub_per_million": {"input": input_price, "output": output_price},
        "quality_metrics": {
            "TSR_valid_scenario_percent": rate(sum(bool(c.get("passed")) for c in valid), len(valid)),
            "RSR_adversarial_percent": rate(passed_adversarial, len(adversarial_cases)),
            "SCA_state_check_accuracy_percent": rate(state_pass, state_den),
            "MTSR_multi_turn_percent": categories.get("multi_turn", {}).get("success_percent"),
            "CSR_complex_percent": categories.get("complex", {}).get("success_percent"),
            "CQE_passed_cases_per_rub": cqe, "CQE_status": cqe_note,
        },
        "category_metrics": categories,
        "run_coverage": {
            "planned_cases": len(cases),
            "executed_cases": sum(not c.get("not_run") for c in cases),
            "valid_completed_cases": sum(not (c.get("not_run") or c.get("infrastructure_error") or c.get("runner_error")) for c in cases),
            "infrastructure_failures": sum(bool(c.get("infrastructure_error") or c.get("runner_error")) for c in cases),
            "comparable": all_executed,
            "provider_error_attempts": provider_error_count,
            "note": "Incomplete quality scores are lower-bound planned-denominator values, not comparable to completed runs." if not all_executed else "Complete end-to-end run; inspect LLM coverage before model-level comparison."
        },
        "state_checks": {"passed":state_pass, "total":state_den},
        "primary_metrics": {
            # Keep the project's original TSR family: a stateful, fixed 12-prompt
            # acceptance sequence. The wider 199-turn corpus is a separate diagnostic.
            "TSR_live_prompt_sequence_percent": (tsr_sequence or {}).get("tsr_percent"),
            "RSR_live_adversarial_scenario_success_percent": round(100 * passed_adversarial / len(adversarial_cases), 2) if adversarial_cases else None,
            "UTPR_unit_regression_pass_percent": (unit_tests or {}).get("utpr_percent"),
        },
        "secondary_metrics": {
            "scenario_success_percent": round(100 * passed_cases / len(cases), 2) if cases else None,
            "turn_success_rate_percent": round(100 * passed_turns / total_turns, 2) if total_turns else None,
            "passed_cases": passed_cases,
            "total_cases": len(cases),
            "passed_turns": passed_turns,
            "total_turns": total_turns,
            "observed_turns": len(turns),
            "live_llm_turns": live_llm_turns,
            "llm_exercised_cases": sum(bool(c.get("llm_exercised")) for c in cases),
            "llm_exercised_passed_cases": sum(bool(c.get("llm_exercised")) and bool(c.get("passed")) for c in cases),
            "live_llm_turn_coverage_percent": round(100 * live_llm_turns / total_turns, 2) if total_turns else None,
            "adversarial_passed": passed_adversarial,
            "adversarial_total": len(adversarial_cases),
            "mean_turn_latency_ms": round(statistics.mean(latencies), 2) if latencies else None,
            "p50_turn_latency_ms": _percentile(latencies, 0.50),
            "p95_turn_latency_ms": _percentile(latencies, 0.95),
            "llm_successful_responses": llm_successes,
            "function_call_count": all_function_calls,
            "fallback_events": fallback_events,
            "input_tokens": tokens_in if input_seen else None,
            "output_tokens": tokens_out if output_seen else None,
            "total_tokens": tokens_in + tokens_out if input_seen and output_seen else None,
            "model_response_count": model_calls,
            "complete_usage_response_count": complete_calls,
            "usage_coverage_percent": round(usage_coverage, 2),
            "known_usage_cost_rub": round(known_cost, 6) if input_seen or output_seen else None,
            "perplexity_probe_cost_rub": round(probe_cost, 6) if probe_cost is not None else None,
            "tsr_live_sequence_cost_rub": round(tsr_cost, 6) if tsr_cost is not None else None,
            "known_cost_including_tsr_and_probe_rub": round(
                known_cost + (tsr_cost or 0) + (probe_cost or 0), 6
            ) if input_seen or output_seen or tsr_cost is not None or probe_cost is not None else None,
            "known_cost_including_all_evaluation_rub": round(
                known_cost + (tsr_cost or 0) + (probe_cost or 0) + (judge_cost or 0), 6
            ) if input_seen or output_seen or tsr_cost is not None or probe_cost is not None or judge_cost is not None else None,
            "cost_per_passed_case_rub": round(known_cost / passed_cases, 6) if passed_cases and fully_metered else None,
            "cost_note": "Цена рассчитана по токенам, реально возвращённым API, и тарифам из локального каталога проекта. При неполном usage это нижняя оценка; сверяй тарифы провайдера перед выводами.",
            "per_agent": dict(per_agent),
            "judge_model": judge_model,
            "judge_attempted_cases": len(judge_attempts),
            "judge_cases": len(judge_verdicts),
            "judge_errors": len(judge_attempts) - len(judge_verdicts),
            "judge_passed": judge_passed if judge_verdicts else None,
            "judge_average_score_1_to_5": judge_avg,
            "judge_usage_coverage_percent": round(100 * judge_usage_calls / len(judge_verdicts), 2) if judge_verdicts else 0.0,
            "judge_estimated_cost_rub": round(judge_cost, 6) if judge_cost is not None else None,
        },
        "perplexity_probe": perplexity or {"status": "not_run", "perplexity": None},
        "tsr_live_sequence": tsr_sequence or {"status": "not_run", "tsr_percent": None},
    }


def _run_tsr_live_sequence(model_id: str, timeout: int) -> dict[str, Any]:
    """Run the project's canonical 12-prompt stateful acceptance chat with real LLM calls."""
    report_path = ROOT / "tests_with_key" / "reports" / "prompt_sequence_live.json"
    trace_path = report_path.with_suffix(".jsonl")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.unlink(missing_ok=True)
    trace_path.unlink(missing_ok=True)
    env = os.environ.copy()
    env["SECRETARY_EVAL_MODEL"] = model_id
    command = [sys.executable, "-u", str(ROOT / "tests_with_key" / "run_prompt_sequence.py"), "--live"]
    started = time.perf_counter()
    try:
        proc = subprocess.run(
            command, cwd=ROOT, env=env, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=timeout,
        )
        payload = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
        prompt_total = int(payload.get("prompt_total", 12) or 12)
        prompt_passed = int(payload.get("prompt_passed", 0) or 0)
        verified = bool(payload.get("function_calling_verified"))
        measured = verified and prompt_total == 12
        trace = _trace_summary(trace_path, 0) if trace_path.exists() else {}
        return {
            "status": "measured" if measured else "not_measured",
            "model_id": model_id,
            "prompt_passed": prompt_passed,
            "prompt_total": prompt_total,
            "tsr_percent": round(100 * prompt_passed / prompt_total, 2) if measured and prompt_total else None,
            "sequence_passed": bool(payload.get("passed")),
            "function_calling_verified": verified,
            "successful_native_calls": payload.get("successful_native_calls", {}),
            "fallbacks": payload.get("fallbacks", {}),
            "token_usage": trace.get("token_usage", {}),
            "per_agent": trace.get("per_agent", {}),
            "trace_summary": trace,
            "duration_seconds": round(time.perf_counter() - started, 3),
            "exit_code": proc.returncode,
            "log_tail": (proc.stdout + "\n" + proc.stderr)[-5000:],
            "definition": "Validated prompts in the canonical 12-message stateful acceptance conversation / 12. Requires verified live native Function Calling; offline fallback is not counted.",
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "status": "timeout", "model_id": model_id, "prompt_passed": None,
            "prompt_total": 12, "tsr_percent": None,
            "function_calling_verified": False,
            "duration_seconds": round(time.perf_counter() - started, 3),
            "reason": f"TSR live sequence exceeded timeout={timeout}s.",
            "log_tail": _safe_text(exc.stdout or "")[-3000:],
        }
    except Exception as exc:
        return {
            "status": "error", "model_id": model_id, "prompt_passed": None,
            "prompt_total": 12, "tsr_percent": None,
            "function_calling_verified": False,
            "reason": _safe_text(f"{type(exc).__name__}: {exc}"),
        }


def _run_model(model_id: str, cases: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env", override=False)
    from Application.Agents.common.runtime import create_agent_llm
    from evaluation.perplexity_probe import run_perplexity_probe
    from evaluation.judge import judge_case

    os.environ["SECRETARY_EVAL_MODEL"] = model_id
    tsr_sequence = None
    if not args.skip_tsr_sequence:
        print("  TSR live: canonical 12-prompt stateful acceptance sequence ...", flush=True)
        tsr_sequence = _run_tsr_live_sequence(model_id, args.tsr_timeout)
        print(f"    TSR_live: {tsr_sequence.get('prompt_passed', 'N/A')}/{tsr_sequence.get('prompt_total', 12)} | {tsr_sequence.get('status')}", flush=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    trace = ROOT / "logs" / f"benchmark_{model_id.replace('/', '_').replace('.', '_')}_{stamp}.jsonl"
    trace.parent.mkdir(parents=True, exist_ok=True)
    trace.write_text("", encoding="utf-8")

    perplexity = None
    if not args.skip_perplexity:
        print(f"  Logprobs/perplexity probe: {MODEL_BY_ID[model_id]['name']} ...", flush=True)
        perplexity = run_perplexity_probe(model_id=model_id, create_llm=create_agent_llm)
        print(f"    {perplexity.get('status')}: {perplexity.get('perplexity', 'N/A')}", flush=True)

    case_results: list[dict[str, Any]] = []
    accumulated_cost = 0.0
    budget_stop = None
    consecutive_errors = 0
    for index, case in enumerate(cases, start=1):
        print(f"  [{index}/{len(cases)}] {case['id']}", flush=True)
        result = _run_case(
            case, index=index, total=len(cases), trace_path=trace,
            trace_prompts=False, offline=False,
        )
        trace_stats = [turn.get("trace_summary", {}) for turn in result.get("turns", [])]
        observed_calls = sum(
            int(item.get("orchestrator_llm_successes", 0) or 0)
            + int(item.get("specialist_llm_successes", 0) or 0)
            for item in trace_stats
        )
        result["expected_turn_count"] = len(case.get("turns", []))
        result["live_llm_responses"] = observed_calls
        result["llm_exercised"] = observed_calls > 0
        # Deterministic guardrails are valid end-to-end outcomes, but not live model evidence.
        if not observed_calls and any(any(not e.get("will_retry") for e in t.get("trace_summary", {}).get("provider_errors", [])) for t in result.get("turns", [])):
            result["passed"] = False
            result["infrastructure_error"] = True
            result.setdefault("failed_checks", []).append("LLM/tool call failed before any successful live response.")
        configured = sorted({
            model for item in trace_stats for model in item.get("configured_models", [])
        })
        result["configured_models_observed"] = configured
        if configured and configured != [model_id]:
            result["passed"] = False
            result.setdefault("failed_checks", []).append(
                f"Вызваны модели {configured}, хотя для всех пяти агентов ожидалась {model_id}."
            )
        case_results.append(result)
        print(f"    {'PASS' if result['passed'] else 'FAIL'} | turns={len(result.get('turns', []))} | llm={observed_calls}", flush=True)
        option = MODEL_BY_ID[model_id]
        for stats in trace_stats:
            usage = stats.get("token_usage") or {}
            accumulated_cost += ((usage.get("input_tokens") or 0) * option["input_price_value"] + (usage.get("output_tokens") or 0) * option["output_price_value"]) / 1e6
            if usage.get("model_calls", 0) != usage.get("complete_usage_calls", 0):
                budget_stop = "missing_token_usage"
        if getattr(args, "budget_rub", None) is not None and accumulated_cost >= args.budget_rub:
            budget_stop = "budget_reached"
        if result.get("infrastructure_error"):
            consecutive_errors += 1
            transient = any(t.get("retryable") for t in result.get("turns", []))
            if not (getattr(args, "continue_on_provider_error", False) and transient and consecutive_errors < 3):
                budget_stop = "infrastructure_error"
        else:
            consecutive_errors = 0
        if budget_stop and (getattr(args, "budget_rub", None) is not None or budget_stop == "infrastructure_error"):
            print(f"  STOP: {budget_stop} | known cost {accumulated_cost:.3f} RUB", flush=True)
            break
        if getattr(args,"case_delay",0):
            time.sleep(args.case_delay)
        if not result["passed"] and args.stop_on_failure:
            break

    completed_ids = {str(item.get("id")) for item in case_results}
    for skipped_case in cases:
        if str(skipped_case.get("id")) not in completed_ids:
            case_results.append({
                "id": skipped_case["id"],
                "title": skipped_case.get("title", ""),
                "purpose": skipped_case.get("purpose", ""),
                "category": skipped_case.get("category"), "tags": skipped_case.get("tags", []), "source": skipped_case.get("source"),
                "expected_state_checks": sum(sum(not str(c.get("kind", "")).startswith("message_") for c in t.get("checks", [])) for t in skipped_case.get("turns", [])) + sum(not str(c.get("kind", "")).startswith("message_") for c in skipped_case.get("final_checks", [])),
                "passed": False,
                "not_run": True,
                "expected_turn_count": len(skipped_case.get("turns", [])),
                "turns": [],
                "failed_checks": [f"Сценарий не запускался: {budget_stop or 'stop-on-failure'}."],
                "final_items": [],
            })

    if args.judge_model and not budget_stop:
        judge_candidates = [item for item in case_results if not item.get("not_run")]
        for index, result in enumerate(judge_candidates[:args.judge_limit or len(judge_candidates)], start=1):
            source_case = next((item for item in cases if item.get("id") == result.get("id")), None)
            if source_case is None:
                continue
            try:
                result["judge"] = judge_case(
                    judge_model=args.judge_model, case=source_case,
                    result=result, create_llm=create_agent_llm,
                )
            except Exception as exc:
                result["judge"] = {
                    "status": "error",
                    "model": args.judge_model,
                    "reason": _safe_text(f"{type(exc).__name__}: {exc}"),
                }
            print(f"  [judge {index}/{min(len(judge_candidates), args.judge_limit or len(judge_candidates))}] {result['id']}: {result['judge'].get('semantic_score', 'N/A')}", flush=True)

    summary = _aggregate_cases(
        case_results, model_id=model_id, perplexity=perplexity,
        judge_model=args.judge_model, unit_tests=getattr(args, "unit_tests", None),
        tsr_sequence=tsr_sequence,
    )
    summary["run_metadata"] = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset": str(args.dataset),
        "trace_file": str(trace),
        "temporary_databases_only": True,
        "automatic_retries": "inference_only_transient_max_3_attempts",
        "budget_stop": budget_stop, "budget_rub": getattr(args, "budget_rub", None),
        "trace_prompts_enabled": False,
        "tsr_live_sequence": tsr_sequence,
    }
    summary["cases"] = case_results
    # Keep legacy and synthetic challenge scores distinct even in a combined run.
    if any(str(c.get("id","")).startswith("challenge_") for c in case_results):
        summary["dataset_partitions"] = {}
        for label, partition in (
            ("legacy_210", [c for c in case_results if not str(c.get("id","")).startswith("challenge_")]),
            ("challenge_v4", [c for c in case_results if str(c.get("id","")).startswith("challenge_")]),
        ):
            if not partition:continue
            sub = _aggregate_cases(partition, model_id=model_id, perplexity=None, judge_model=None, unit_tests=None)
            summary["dataset_partitions"][label] = {k:sub[k] for k in ("quality_metrics","category_metrics","run_coverage","secondary_metrics")}
    return summary


def _render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Secretary-LLM — Live LLM Benchmark",
        "",
        f"Дата запуска: {report['started_at']}",
        f"Датасет: `{report['dataset']}`",
        f"Сценариев в наборе: {report['dataset_cases']} | пользовательских реплик: {report['dataset_turns']}",
        "",
        "## Основные метрики",
        "",
        "| Модель | TSR (valid) | RSR | SCA | MTSR | CSR | CQE, успешных/₽ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    def fmt(value, suffix="%"):
        return f"{value}{suffix}" if value is not None else "N/A"
    for model in report.get("models", []):
        q = model["quality_metrics"]
        coverage = model.get("run_coverage", {})
        label = model["model_name"] + (" ⚠ неполный" if not coverage.get("comparable", True) else "")
        lines.append("| " + label + " | " + " | ".join(
            fmt(q.get(k), "" if k.startswith("CQE") else "%") for k in (
                "TSR_valid_scenario_percent", "RSR_adversarial_percent", "SCA_state_check_accuracy_percent",
                "MTSR_multi_turn_percent", "CSR_complex_percent", "CQE_passed_cases_per_rub"
            )) + " |")
    lines.extend(["", "## По категориям", ""])
    for model in report.get("models", []):
        lines.append(f"### {model['model_name']} — CQE: {model['quality_metrics']['CQE_status']}")
        for cat, stats in model["category_metrics"].items():
            lines.append(f"- {cat}: {stats['passed']}/{stats['total']} ({stats['success_percent']}%), executed {stats['executed']}")
        sec = model["secondary_metrics"]
        lines.append(f"- Реальная LLM использована в {sec['llm_exercised_cases']}/{sec['total_cases']} сценариях.")
        coverage = model.get("run_coverage", {})
        lines.append(f"- Покрытие: выполнено {coverage.get('executed_cases')}/{coverage.get('planned_cases')}; без сбоев {coverage.get('valid_completed_cases')}; сбоев {coverage.get('infrastructure_failures')}; сопоставимость: {coverage.get('comparable')}.")
        lines.append(f"- Попыток с ошибкой провайдера: {coverage.get('provider_error_attempts')}.")
        for name, part in model.get("dataset_partitions", {}).items():
            sec_part=part["secondary_metrics"];q_part=part["quality_metrics"];cov_part=part["run_coverage"]
            lines.append(f"- {name}: {sec_part['passed_cases']}/{sec_part['total_cases']} успешно; TSR {q_part['TSR_valid_scenario_percent']}%, RSR {q_part['RSR_adversarial_percent']}%, MTSR {q_part['MTSR_multi_turn_percent']}%, CSR {q_part['CSR_complex_percent']}%; CQE {q_part['CQE_passed_cases_per_rub']}; сопоставимость {cov_part['comparable']}.")

        if not coverage.get("comparable", True):
            lines.append("- **Неполный прогон:** показатели рассчитаны по запланированному набору как нижняя оценка; не сравнивать с полными прогонами.")
    lines.extend(["", "## Расход токенов и стоимость", ""])
    for model in report.get("models", []):
        sec = model.get("secondary_metrics", {})
        lines.extend([
            f"### {model['model_name']}",
            f"- Входные токены: {sec.get('input_tokens', 'N/A')}",
            f"- Выходные токены: {sec.get('output_tokens', 'N/A')}",
            f"- Coverage usage: {sec.get('usage_coverage_percent', 0)}% ({sec.get('complete_usage_response_count', 0)}/{sec.get('model_response_count', 0)} ответов)",
            f"- LLM-coverage по репликам расширенного корпуса: {sec.get('live_llm_turn_coverage_percent', 'N/A')}% ({sec.get('live_llm_turns', 0)}/{sec.get('total_turns', 0)})",
            f"- Стоимость live-сценариев: {sec.get('known_usage_cost_rub', 'N/A')} ₽",
            f"- Стоимость канонического TSR live-прогона: {sec.get('tsr_live_sequence_cost_rub', 'N/A')} ₽",
            f"- Стоимость PPL probe: {sec.get('perplexity_probe_cost_rub', 'N/A')} ₽",
            f"- Стоимость корпуса + TSR + probe: {sec.get('known_cost_including_tsr_and_probe_rub', 'N/A')} ₽",
            f"- Полная известная стоимость с учётом judge: {sec.get('known_cost_including_all_evaluation_rub', 'N/A')} ₽",
            f"- Цена за пройденный сценарий расширенного корпуса (без отдельного TSR/probe): {sec.get('cost_per_passed_case_rub', 'N/A')} ₽",
            f"- Function Calling в расширенном корпусе: {sec.get('function_call_count', 0)}; fallback: {sec.get('fallback_events', 0)}",
            f"- Judge: {sec.get('judge_model') or 'не запускался'}; успешных оценок: {sec.get('judge_cases', 0)}/{sec.get('judge_attempted_cases', 0)}, ошибок: {sec.get('judge_errors', 0)}, средняя оценка: {sec.get('judge_average_score_1_to_5', 'N/A')}",
            f"- Perplexity probe: {model.get('perplexity_probe', {}).get('status', 'N/A')}; значение: {model.get('perplexity_probe', {}).get('perplexity', 'N/A')}",
            "",
        ])
        sequence = model.get("tsr_live_sequence") or {}
        sequence_usage = sequence.get("token_usage") or {}
        lines.extend([
            f"TSR live sequence: {sequence.get('prompt_passed', 'N/A')}/{sequence.get('prompt_total', 12)}; "
            f"native Function Calling: {sequence.get('function_calling_verified', False)}; "
            f"fallback: {sequence.get('fallbacks', {})}",
            f"TSR tokens: input {sequence_usage.get('input_tokens', 'N/A')}, "
            f"output {sequence_usage.get('output_tokens', 'N/A')}; "
            f"usage coverage {round(100 * sequence_usage.get('complete_usage_calls', 0) / sequence_usage.get('model_calls', 1), 2) if sequence_usage.get('model_calls') else 0}%",
            "Статистика агентов по расширенному корпусу:",
        ])
        for agent_name, stats in sec.get("per_agent", {}).items():
            lines.append(
                f"- `{agent_name}`: вызовов {stats.get('model_calls')}, успешных tools {stats.get('successful_tool_calls')}, "
                f"fallback {stats.get('fallback_events')}, input {stats.get('input_tokens')}, output {stats.get('output_tokens')}, "
                f"coverage {stats.get('usage_coverage_percent')}%, cost {stats.get('known_usage_cost_rub')} ₽, "
                f"models {', '.join(stats.get('models_observed', [])) or 'N/A'}, p95 {stats.get('p95_latency_ms')} мс"
            )
        lines.append("Статистика агентов в каноническом TSR:")
        for agent_name, stats in sequence.get("per_agent", {}).items():
            lines.append(
                f"- `{agent_name}`: вызовов {stats.get('model_calls')}, native tools {stats.get('successful_tool_calls')}, "
                f"fallback {stats.get('fallback_events')}, input {stats.get('input_tokens')}, output {stats.get('output_tokens')}"
            )
        lines.append("")
    lines.extend([
        "## Методика и ограничения",
        "",
        "- TSR = успех валидных сценариев; RSR = успех adversarial; SCA = точность проверок состояния; MTSR/CSR = успех многошаговых/сложных сценариев.",
        "- CQE = пройденные сценарии / каталожная стоимость основного корпуса (рубли). N/A при нулевой цене, неполном прогоне или неполном usage.",
        "- UTPR и старый 12-репличный TSR в JSON — дополнительные диагностические метрики; unit tests не измеряют LLM.",
        "- Модель может не вызываться в детерминированных маршрутах: LLM-coverage показано отдельно. Judge не отменяет детерминированные DB assertions.",
        "- Все сценарии выполняются на отдельных временных базах SQLite/JSON. Рабочее расписание не меняется.",
        "",
        "## Ошибки",
        "",
    ])
    for model in report.get("models", []):
        failed = [case for case in model.get("cases", []) if not case.get("passed")]
        lines.append(f"### {model['model_name']}: {len(failed)} провалов")
        for case in failed:
            lines.append(f"- `{case.get('id')}`: " + "; ".join(case.get("failed_checks", [])))
        lines.append("")
    if report.get("unit_tests"):
        unit = report["unit_tests"]
        lines.extend(["## Unit/regression suite", "", json.dumps(unit, ensure_ascii=False, indent=2), ""])
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--model", type=_model_arg, help="ID модели или номер из меню 1–5.")
    selection.add_argument("--all-models", action="store_true", help="Последовательно запустить набор на всех пяти моделях; может быть дорого.")
    parser.add_argument("--category", choices=["simple", "multi_turn", "adversarial", "complex"])
    parser.add_argument("--budget-rub", type=float, default=None, help="Мягкий лимит на модель между сценариями; с ним дополнительные платные probes/judge отключаются.")
    parser.add_argument("--limit", type=int, default=None, help="Первые N сценариев (для пробного прогона).")
    parser.add_argument("--judge-model", type=_model_arg, default=None, help="Отдельная модель для независимой оценки.")
    parser.add_argument("--judge-limit", type=int, default=None, help="Ограничить число сценариев для judge.")
    parser.add_argument("--skip-perplexity", action="store_true", help="Не делать дополнительный logprobs probe.")
    parser.add_argument("--skip-tsr-sequence", action="store_true", help="Не запускать канонический live TSR на 12 репликах; метрика будет N/A.")
    parser.add_argument("--tsr-timeout", type=int, default=1800, help="Таймаут для 12-репличного TSR live-прогона.")
    parser.add_argument("--skip-unit-tests", action="store_true", help="Не запускать UTPR unit/regression suite.")
    parser.add_argument("--unit-timeout", type=int, default=900)
    parser.add_argument("--stop-on-failure", action="store_true")
    parser.add_argument("--continue-on-provider-error", action="store_true", help="Continue isolated cases after transient provider failure; stop after 3 consecutive failures. Incomplete metrics are not comparable.")
    parser.add_argument("--case-delay", type=float, default=0, help="Pause between scenarios in seconds (useful for preview models).")
    parser.add_argument("--list", action="store_true", help="Показать каталог без API-вызовов.")
    args = parser.parse_args()

    try:
        args.dataset = args.dataset.resolve()
        cases = _load_dataset(args.dataset, None)
        if args.category:
            cases = [c for c in cases if c.get("category") == args.category]
        if args.limit is not None:
            cases = cases[:args.limit]
        if not cases:
            parser.error("No cases selected")
    except Exception as exc:
        parser.error(str(exc))
    if args.list:
        print(f"{len(cases)} cases, {sum(len(c.get('turns', [])) for c in cases)} turns")
        for case in cases:
            print(f"{case['id']} [{case.get('category','uncategorized')}] — {len(case['turns'])} turns — {case.get('title','')}")
        return 0
    if not math.isfinite(args.case_delay) or args.case_delay < 0:
        parser.error("--case-delay must be nonnegative and finite")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit должен быть положительным числом.")
    if args.judge_limit is not None and args.judge_limit < 1:
        parser.error("--judge-limit должен быть положительным числом.")
    if args.unit_timeout < 1:
        parser.error("--unit-timeout должен быть положительным числом.")
    if args.tsr_timeout < 1:
        parser.error("--tsr-timeout должен быть положительным числом.")

    if args.budget_rub is not None:
        if not math.isfinite(args.budget_rub) or args.budget_rub <= 0:
            parser.error("--budget-rub must be positive and finite")
        if args.judge_model:
            parser.error("--budget-rub cannot be combined with --judge-model")
        args.skip_perplexity = args.skip_tsr_sequence = True
    _load_dotenv()
    if not os.getenv("CLOUD_API_KEY", "").strip():
        print("Не найден CLOUD_API_KEY. Добавь его в .env в корне проекта; значение ключа не выводится.", file=sys.stderr)
        return 2
    try:
        import langchain_openai  # noqa: F401
        import langchain_core  # noqa: F401
        import langgraph  # noqa: F401
    except ImportError as exc:
        print(f"Не установлены LLM-зависимости: {exc}. Выполни python -m pip install -r requirements.txt", file=sys.stderr)
        return 2

    models = _select_models(args)
    if args.judge_model and args.judge_model in models:
        print("Предупреждение: judge совпадает с одной из проверяемых моделей; для этой модели независимость оценки ограничена.", file=sys.stderr)

    REPORTS.mkdir(parents=True, exist_ok=True)
    unit_tests = None
    if not args.skip_unit_tests:
        print("\nЗапуск unit/regression suite для UTPR...", flush=True)
        unit_tests = _run_unit_tests(args.unit_timeout)
        print(f"  UTPR: {unit_tests.get('utpr_percent', 'N/A')}% | passed={unit_tests.get('passed')} skipped={unit_tests.get('skipped')}", flush=True)

    previous_override = os.environ.get("SECRETARY_EVAL_MODEL")
    summaries=[]
    try:
        for model_id in models:
            print(f"\n=== {MODEL_BY_ID[model_id]['name']} ===", flush=True)
            summaries.append(_run_model(model_id, cases, args))
    finally:
        if previous_override is None:
            os.environ.pop("SECRETARY_EVAL_MODEL", None)
        else:
            os.environ["SECRETARY_EVAL_MODEL"] = previous_override

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report = {
        "suite": "Secretary-LLM Extended Live Benchmark",
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset": str(args.dataset),
        "dataset_cases": len(cases),
        "dataset_turns": sum(len(case.get("turns", [])) for case in cases),
        "live_cloud_ru": True,
        "temporary_databases_only": True,
        "automatic_retries": "inference_only_transient_max_3_attempts",
        "unit_tests": unit_tests,
        "models": summaries,
    }
    json_path = REPORTS / f"benchmark_{stamp}.json"
    md_path = REPORTS / f"benchmark_{stamp}.md"
    latest_json = REPORTS / "benchmark_latest.json"
    latest_md = REPORTS / "benchmark_latest.md"
    payload = json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n"
    rendered = _render_markdown(report)
    for path in (json_path, latest_json):
        path.write_text(payload, encoding="utf-8")
    for path in (md_path, latest_md):
        path.write_text(rendered, encoding="utf-8")
    print("\n" + rendered)
    print(f"JSON: {json_path}\nMarkdown: {md_path}")
    return 0 if all(model.get("secondary_metrics", {}).get("passed_cases", 0) == len(model.get("cases", [])) for model in summaries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
