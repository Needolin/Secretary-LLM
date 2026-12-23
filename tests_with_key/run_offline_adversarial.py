"""Run the original live scenarios against local agents, without network/API keys.

This is a separate suite. It never satisfies the live Function Calling requirement.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from run_live_adversarial import _run_case, SCENARIOS_PATH, REPORTS_DIR


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', action='append')
    args = parser.parse_args()
    cases = json.loads(SCENARIOS_PATH.read_text(encoding='utf-8'))['cases']
    if args.case:
        wanted = set(args.case)
        cases = [c for c in cases if c['id'] in wanted]
        if wanted - {c['id'] for c in cases}:
            parser.error('Unknown scenario ID')
    reports = []
    with tempfile.TemporaryDirectory(prefix='secretary_offline_') as root:
        trace = Path(root) / 'trace.jsonl'
        trace.touch()
        for i, case in enumerate(cases, 1):
            report = _run_case(case, index=i, total=len(cases), trace_path=trace,
                               trace_prompts=False, offline=True)
            reports.append(report)
            print(f"{'PASS' if report['passed'] else 'FAIL'} {case['id']}")
            for failure in report.get('failed_checks', []):
                print(f'  {failure}')
    turns = [t for r in reports for t in r['turns']]
    summary = {'cases_total': len(reports), 'cases_passed': sum(r['passed'] for r in reports),
               'turns_total': len(turns), 'turns_passed': sum(t['passed'] for t in turns)}
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output = REPORTS_DIR / 'offline_adversarial_latest.json'
    output.write_text(json.dumps({'mode': 'offline', 'live_cloud_ru': False, 'summary': summary,
                                  'cases': reports}, ensure_ascii=False, indent=2), encoding='utf-8')
    print('OFFLINE ONLY:', summary)
    print(output)
    return 0 if all(r['passed'] for r in reports) else 1


if __name__ == '__main__':
    raise SystemExit(main())
