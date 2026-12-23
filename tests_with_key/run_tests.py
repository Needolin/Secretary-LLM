from __future__ import annotations

import json
import sys
import time
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TESTS_ROOT = PROJECT_ROOT / "tests"
KEY_TESTS_ROOT = Path(__file__).resolve().parent
REPORTS_DIR = KEY_TESTS_ROOT / "reports"
SCENARIO_FILE = KEY_TESTS_ROOT / "scenarios.json"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class CapturingResult(unittest.TextTestResult):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.outcomes: list[dict[str, str]] = []

    def addSuccess(self, test: unittest.case.TestCase) -> None:
        super().addSuccess(test)
        self.outcomes.append({"test": str(test), "status": "passed"})

    def addFailure(self, test: unittest.case.TestCase, err: Any) -> None:
        super().addFailure(test, err)
        self.outcomes.append({"test": str(test), "status": "failed", "details": self._exc_info_to_string(err, test)})

    def addError(self, test: unittest.case.TestCase, err: Any) -> None:
        super().addError(test, err)
        self.outcomes.append({"test": str(test), "status": "error", "details": self._exc_info_to_string(err, test)})

    def addSkip(self, test: unittest.case.TestCase, reason: str) -> None:
        super().addSkip(test, reason)
        self.outcomes.append({"test": str(test), "status": "skipped", "details": reason})


class CapturingRunner(unittest.TextTestRunner):
    resultclass = CapturingResult


def run_group(label: str, start_dir: Path) -> dict[str, Any]:
    loader = unittest.TestLoader()
    suite = loader.discover(str(start_dir), pattern="test_*.py")
    started = time.perf_counter()
    result = CapturingRunner(verbosity=2).run(suite)
    elapsed = round(time.perf_counter() - started, 3)
    return {
        "group": label,
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "skipped": len(result.skipped),
        "passed": result.testsRun - len(result.failures) - len(result.errors) - len(result.skipped),
        "duration_seconds": elapsed,
        "outcomes": result.outcomes,
    }


def main() -> int:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    scenarios = json.loads(SCENARIO_FILE.read_text(encoding="utf-8"))
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")

    print("\n=== SECRETARY-LLM: FULL LOCAL TEST RUN ===\n")
    core = run_group("existing_project_tests", TESTS_ROOT)
    focused = run_group("tests_with_key", KEY_TESTS_ROOT)

    groups = [core, focused]
    total = {
        "tests_run": sum(group["tests_run"] for group in groups),
        "passed": sum(group["passed"] for group in groups),
        "failures": sum(group["failures"] for group in groups),
        "errors": sum(group["errors"] for group in groups),
        "skipped": sum(group["skipped"] for group in groups),
        "duration_seconds": round(sum(group["duration_seconds"] for group in groups), 3),
    }
    failed = [
        outcome
        for group in groups
        for outcome in group["outcomes"]
        if outcome["status"] in {"failed", "error"}
    ]
    report = {
        "suite": scenarios.get("suite"),
        "started_at": started_at,
        "project_root": str(PROJECT_ROOT),
        "scenario_catalog": [
            {"id": case["id"], "title": case["title"], "purpose": case["purpose"]}
            for case in scenarios.get("cases", [])
        ],
        "summary": total,
        "groups": groups,
        "failed_tests": failed,
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    timestamped_json = REPORTS_DIR / f"report_{timestamp}.json"
    timestamped_txt = REPORTS_DIR / f"report_{timestamp}.txt"
    latest_json = REPORTS_DIR / "latest_report.json"
    latest_txt = REPORTS_DIR / "latest_report.txt"

    rendered = json.dumps(report, ensure_ascii=False, indent=2)
    for path in (timestamped_json, latest_json):
        path.write_text(rendered + "\n", encoding="utf-8")

    lines = [
        "SECRETARY-LLM — LOCAL TEST REPORT",
        f"Started: {started_at}",
        "",
        f"Total: {total['tests_run']} | Passed: {total['passed']} | Failed: {total['failures']} | Errors: {total['errors']} | Skipped: {total['skipped']}",
        f"Duration: {total['duration_seconds']} sec",
        "",
    ]
    for group in groups:
        lines.append(
            f"[{group['group']}] {group['tests_run']} run, {group['passed']} passed, "
            f"{group['failures']} failed, {group['errors']} errors, {group['skipped']} skipped"
        )
        for outcome in group["outcomes"]:
            if outcome["status"] != "passed":
                lines.append(f"  - {outcome['status'].upper()}: {outcome['test']}")
                if outcome.get("details"):
                    lines.append(outcome["details"])
        lines.append("")
    if failed:
        lines.append("FAILED TEST DETAILS")
        for item in failed:
            lines.extend([f"\n--- {item['test']} ---", item.get("details", "")])
    lines.extend([
        "",
        f"Scenario catalog: {SCENARIO_FILE}",
        f"Agent trace (when running the web app): {PROJECT_ROOT / 'logs' / 'agent_trace.jsonl'}",
    ])
    text_report = "\n".join(lines) + "\n"
    for path in (timestamped_txt, latest_txt):
        path.write_text(text_report, encoding="utf-8")

    print("\n=== SUMMARY ===")
    print(text_report)
    print(f"\nReport written to: {latest_json}")
    print(f"Report written to: {latest_txt}")
    return 1 if total["failures"] or total["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
