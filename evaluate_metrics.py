#!/usr/bin/env python3
"""Run Secretary-LLM's existing test suites and report measured pass rates.
Python 3.10+; standard library only. Run against a disposable test database.
"""
import argparse
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

SUITES = [
    ('TSR', 'offline', 'run_prompt_sequence.py', [], 12, 90),
    ('RSR', 'offline', 'run_offline_adversarial.py', [], 14, 85),
    ('UTPR', 'offline', 'run_tests.py', [], 258, 95),
]
LIVE = ('TSR_live', 'live', 'run_prompt_sequence.py', ['--live'], 12, 90)
ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')


def parse_counts(raw, key, expected, custom=None):
    """Never infer success from exit code alone. Fail closed on ambiguous logs."""
    log = ANSI.sub('', raw)
    if custom:
        pairs = []
        for m in re.finditer(custom, log, re.I | re.M):
            pairs.append((int(m.group('passed')), int(m.group('total'))))
        return choose(pairs, expected, False)
    if key == 'UTPR':
        # unittest standard summary: Ran N tests ... OK / FAILED (...).
        ran = list(re.finditer(r'^Ran (\d+) tests? in .*$', log, re.M))
        if len(ran) == 1:
            total = int(ran[0].group(1))
            after = log[ran[0].end():]
            status = re.search(r'^(OK|FAILED)(?:\s*\(([^\n]*)\))?\s*$', after, re.M)
            if status:
                excluded = sum(int(n) for n in re.findall(
                    r'(?:failures|errors|skipped|expected failures|unexpected successes)=(\d+)',
                    status.group(2) or ''))
                if status.group(1) == 'FAILED' and not excluded:
                    return None
                return choose([(total-excluded, total)], expected, False)
        # pytest final summary; skipped/xfail/xpass are not counted as passes.
        summaries = re.findall(r'^=+\s*(.*?)\s+in\s+[\d.]+s\s*=+\s*$', log, re.M)
        if summaries:
            counts = {label: int(n) for n, label in re.findall(
                r'(\d+)\s+(passed|failed|errors?|skipped|xfailed|xpassed|deselected)', summaries[-1])}
            if counts and 'deselected' not in counts:
                return choose([(counts.get('passed', 0), sum(counts.values()))], expected, False)
    # Recognize explicit result summaries only, not arbitrary progress counters.
    candidates = []
    for line in log.splitlines():
        if not re.search(r'\b(?:pass(?:ed)?|success(?:ful|es)?|tests?|scenarios?|prompts?|turns?|replies|checks?|results?|summary)\b|РїСЂРѕР№РґРµРЅ|СѓСЃРїРµС€|СЃС†РµРЅР°СЂРё|СЂРµРїР»РёРє|С‚РµСЃС‚|РёС‚РѕРі|Р·Р°РїСЂРѕСЃ', line, re.I):
            continue
        for m in re.finditer(r'(?<![\d/])(\d+)\s*(?:/|out of|РёР·)\s*(\d+)(?![\d/])', line, re.I):
            candidates.append(tuple(map(int, m.groups())))
        # E.g. Passed: 12, Total: 12.
        a = re.search(r'(?:\bpassed\b|СѓСЃРїРµС€РЅРѕ|РїСЂРѕР№РґРµРЅРѕ)\s*[:=]\s*(\d+)', line, re.I)
        b = re.search(r'(?:\btotal\b|РІСЃРµРіРѕ)\s*[:=]\s*(\d+)', line, re.I)
        if a and b:
            candidates.append((int(a.group(1)), int(b.group(1))))
    # Expected denominator identifies the scenario summary rather than e.g. 78 turns.
    # Changed denominators require an explicit custom pattern, unless standard unittest/pytest.
    return choose(candidates, expected, True)


def choose(pairs, expected, require_expected):
    unique = set((p,t) for p,t in pairs if 0 <= p <= t and t > 0)
    if require_expected:
        unique = {pair for pair in unique if pair[1] == expected}
    return next(iter(unique)) if len(unique) == 1 else None


def run_suite(root, out, suite, timeout, patterns):
    key, mode, filename, flags, expected, target = suite
    script = root / 'tests_with_key' / filename
    log_path = out / (key + '.log')
    cmd = [sys.executable, '-u', str(script), *flags]
    result = dict(metric=key, mode=mode, command=cmd, expected_previous_total=expected,
                  target_percent=target, passed=None, total=None, percent=None,
                  status='not_measured', exit_code=None, log=str(log_path))
    started = time.monotonic()
    if not script.is_file():
        log = f'Test script not found: {script}\n'
        result['note'] = 'Missing test script'
    else:
        try:
            proc = subprocess.run(cmd, cwd=root, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, timeout=timeout,
                                  encoding='utf-8', errors='replace')
            log = proc.stdout
            result['exit_code'] = proc.returncode
            counts = parse_counts(log, key, expected, patterns.get(key))
            if counts is None:
                result['note'] = 'No unambiguous result summary; inspect log or use --pattern'
            elif proc.returncode != 0 and not (
                proc.returncode == 1 and counts[0] < counts[1] and (
                    (key == 'UTPR' and (re.search(r'^FAILED(?:\s*\([^\n]*\))?\s*$', log, re.M)
                     or re.search(r'^=+.*\bfailed\b.*\bin [\d.]+s\s*=+\s*$', log, re.M)))
                    or (patterns.get(key) and not re.search(r'^Traceback \(most recent call last\):', log, re.M))
                )
            ):
                result['diagnostic_counts'] = dict(passed=counts[0], total=counts[1])
                result['note'] = 'Non-zero exit; verify suite completed and inspect log or specify an explicit final-summary --pattern'
            elif proc.returncode == 0 and re.search(r'^Traceback \(most recent call last\):', log, re.M):
                result['note'] = 'Traceback found; verify log before reporting'
            else:
                p,t = counts
                result.update(passed=p, total=t, percent=100*p/t, status='measured',
                              target_met=100*p/t >= target)
                if t != expected:
                    result['note'] = 'Denominator differs from previous version'
                if mode == 'live':
                    result['note'] = 'Live flag requested; inspect log to verify actual LLM calls and fallback behavior'
        except subprocess.TimeoutExpired as e:
            log = e.stdout or ''
            if isinstance(log, bytes):
                log = log.decode('utf-8', errors='replace')
            result['note'] = 'Timed out; suite incomplete'
        except OSError as e:
            log = str(e)
            result['note'] = 'Could not launch suite'
    log_path.write_text(log, encoding='utf-8')
    result['duration_seconds'] = round(time.monotonic()-started, 3)
    return result


def self_test():
    assert parse_counts('Prompts passed: 12/12', 'TSR', 12) == (12,12)
    assert parse_counts('Scenarios: 13/14; turns: 77/78', 'RSR', 14) == (13,14)
    assert parse_counts('Ran 258 tests in 0.1s\n\nOK\n', 'UTPR', 258) == (258,258)
    assert parse_counts('Ran 258 tests in 0.1s\nFAILED (failures=2, skipped=1)\n', 'UTPR', 258) == (255,258)
    assert parse_counts('=== 250 passed, 8 skipped in 0.5s ===', 'UTPR', 258) == (250,258)
    assert parse_counts('12/12', 'TSR', 12) is None
    assert parse_counts('Prompts 11/12\nPrompts 12/12', 'TSR', 12) is None
    assert parse_counts('total=15 success=14', 'TSR', 12, r'total=(?P<total>\d+) success=(?P<passed>\d+)') == (14,15)
    print('Parser self-test: 8/8 passed. No project tests executed.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path.cwd(), help='Repository root')
    p.add_argument('--out', type=Path, default=None, help='Output directory (default: new timestamped directory under root)')
    p.add_argument('--live', action='store_true', help='Also run Cloud.ru live sequence; may incur charges')
    p.add_argument('--timeout', type=float, default=600, help='Seconds per test suite')
    p.add_argument('--pattern', action='append', default=[], metavar='KEY=REGEX',
                   help='Override log parser with a regex containing named groups passed and total')
    p.add_argument('--self-test', action='store_true', help='Check parser only, without the project')
    args = p.parse_args()
    if args.self_test:
        self_test(); return 0
    if args.timeout <= 0:
        p.error('--timeout must be positive')
    patterns = {}
    for spec in args.pattern:
        try:
            key, pattern = spec.split('=', 1)
            compiled = re.compile(pattern, re.I | re.M)
            if key not in ('TSR','RSR','UTPR','TSR_live') or not {'passed','total'} <= compiled.groupindex.keys():
                raise ValueError('unknown key or missing named groups passed and total')
            patterns[key] = pattern
        except (ValueError, re.error) as e:
            p.error(f'Invalid --pattern: {e}')
    root = args.root.resolve()
    if not (root / 'tests_with_key').is_dir():
        p.error(f'No tests_with_key directory in {root}; use --root PATH')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    out = args.out.resolve() if args.out else root / ('metrics_' + stamp)
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for suite in SUITES + ([LIVE] if args.live else []):
        print(f'Running {suite[0]} ({suite[1]}) ...', flush=True)
        row = run_suite(root, out, suite, args.timeout, patterns)
        rows.append(row)
        if row['status'] == 'measured':
            print(f"  {row['passed']}/{row['total']} = {row['percent']:.2f}%")
        else:
            print(f"  N/A: {row.get('note', '')}")
    report = dict(timestamp_utc=stamp, repository=str(root), metrics=rows,
                  caveat='Counts extracted from test logs. Offline is not live LLM quality. Live mode/fallback requires log verification.')
    (out / 'metrics.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    lines = ['# Secretary-LLM evaluation', '', f'Run (UTC): {stamp}', '',
             '| Metric | Mode | Passed / total | Rate | Proposed target | Status |',
             '|---|---|---:|---:|---:|---|']
    for r in rows:
        measured = r['status'] == 'measured'
        count = f"{r['passed']}/{r['total']}" if measured else 'N/A'
        rate = f"{r['percent']:.2f}%" if measured else 'N/A'
        status = ('target met' if r['target_met'] else 'below target') if measured else 'not measured'
        lines.append(f"| {r['metric']} | {r['mode']} | {count} | {rate} | {r['target_percent']}% | {status} |")
    lines += ['', '## Notes', '', report['caveat'], '']
    for r in rows:
        lines.append(f"- {r['metric']}: `{Path(r['log']).name}`. {r.get('note','')}")
    (out / 'metrics.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(f'Reports and raw logs: {out}')
    return 0 if all(r['status']=='measured' and r['target_met'] for r in rows) else 1


if __name__ == '__main__':
    sys.exit(main())