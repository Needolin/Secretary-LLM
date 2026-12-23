from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from Application.Agents.OrchestratorAgent.Agent import CommandIntent
from Application.Agents.OrchestratorAgent.llm_config import create_chat_model
from Application.Agents.OrchestratorAgent.prompts import SYSTEM_PROMPT
from evaluation.metrics import calculate_metrics, score_case


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "evaluation" / "intent_cases.json"


def _now() -> datetime:
    timezone_name = os.getenv("SECRETARY_TIMEZONE", "Europe/Amsterdam")
    try:
        return datetime.now(ZoneInfo(timezone_name))
    except ZoneInfoNotFoundError:
        return datetime.now().astimezone()


def _load_cases(path: Path) -> list[dict[str, Any]]:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Не удалось прочитать датасет {path}: {exc}") from exc
    if not isinstance(raw, list) or not raw:
        raise RuntimeError("Датасет должен быть непустым JSON-списком.")
    for index, row in enumerate(raw):
        if not isinstance(row, dict) or not isinstance(row.get("command"), str):
            raise RuntimeError(f"Некорректный тестовый пример с индексом {index}.")
        if not isinstance(row.get("expected_intent"), str):
            raise RuntimeError(f"В примере {index} отсутствует expected_intent.")
        if not isinstance(row.get("expected_fields", {}), dict):
            raise RuntimeError(f"expected_fields в примере {index} должен быть объектом.")
    return raw


def _make_user_content(command: str, now: datetime) -> str:
    return (
        f"Контекст:\n"
        f"Текущая дата и время: {now.isoformat()}\n"
        f"Часовой пояс: {now.tzinfo}\n"
        f"Выбранное расписание: тестовое расписание (Week)\n"
        f"ID выбранного расписания: 1\n\n"
        f"Предыдущие сообщения (только контекст, не выполняй их повторно):\n"
        f"История диалога отсутствует.\n\n"
        f"Новая команда пользователя:\n{command}"
    )


def run_evaluation(dataset: Path, limit: int | None = None) -> dict[str, Any]:
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
    except ImportError as exc:
        raise RuntimeError("Установите зависимости командой python -m pip install -r requirements.txt.") from exc

    cases = _load_cases(dataset)
    if limit is not None:
        if limit < 1:
            raise ValueError("--limit должен быть положительным числом.")
        cases = cases[:limit]

    now = _now()
    parser = create_chat_model("orchestrator").with_structured_output(
        CommandIntent,
        method="function_calling",
    )
    results: list[dict[str, Any]] = []

    for case in cases:
        started = time.perf_counter()
        row: dict[str, Any] = {
            "id": case.get("id", "unnamed"),
            "command": case["command"],
            "expected_intent": case["expected_intent"],
            "expected_fields": case.get("expected_fields", {}),
        }
        try:
            output = parser.invoke([
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=_make_user_content(case["command"], now)),
            ])
            predicted = output if isinstance(output, CommandIntent) else CommandIntent.model_validate(output)
            prediction = predicted.model_dump(exclude_none=True)
            score = score_case(
                expected_intent=case["expected_intent"],
                expected_fields=case.get("expected_fields", {}),
                predicted=prediction,
            )
            row.update(score)
            row["prediction"] = prediction
        except Exception as exc:
            row.update({
                "intent_correct": False,
                "field_checks": {field: False for field in case.get("expected_fields", {})},
                "passed": False,
                "error": f"{type(exc).__name__}: {exc}",
            })
        row["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
        results.append(row)
        marker = "OK" if row["passed"] else "FAIL"
        print(f"[{marker}] {row['id']} ({row['latency_ms']:.0f} ms)")

    settings = None
    try:
        from Application.Agents.common.runtime import load_agent_settings
        settings = load_agent_settings("orchestrator")
    except Exception:
        pass

    return {
        "generated_at": now.isoformat(),
        "model": settings.model if settings else "configured model",
        "dataset": str(dataset),
        "metrics": calculate_metrics(results),
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Оценка качества распознавания намерений OrchestratorAgent.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--limit", type=int, default=None, help="Запустить первые N примеров.")
    parser.add_argument("--output", type=Path, default=None, help="Сохранить подробный JSON-отчёт.")
    parser.add_argument("--min-intent-accuracy", type=float, default=None, help="Порог точности намерений в процентах.")
    args = parser.parse_args()

    try:
        report = run_evaluation(args.dataset, args.limit)
    except Exception as exc:
        print(f"Оценка не выполнена: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print("\nМетрики:")
    for key, value in report["metrics"].items():
        print(f"  {key}: {value}")

    if args.output is not None:
        try:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"\nОтчёт сохранён: {args.output}")
        except OSError as exc:
            print(f"Не удалось сохранить отчёт: {exc}", file=sys.stderr)
            return 1

    if args.min_intent_accuracy is not None:
        accuracy = report["metrics"]["intent_accuracy_percent"]
        if accuracy < args.min_intent_accuracy:
            print(
                f"Точность намерений {accuracy}% ниже порога {args.min_intent_accuracy}%.",
                file=sys.stderr,
            )
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
