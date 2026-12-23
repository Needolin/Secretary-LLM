"""Reproduce the supplied 12 prompts; --live enables Cloud.ru agent calls."""
import argparse
import json
from collections import Counter
import os
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--live',action='store_true')
args=parser.parse_args()
if args.live:
    from dotenv import load_dotenv
    load_dotenv(ROOT/'.env')
    if not os.getenv('CLOUD_API_KEY') or os.getenv('CLOUD_API_KEY')=='PUT_YOUR_CLOUD_RU_KEY_HERE':
        parser.error('Set CLOUD_API_KEY in .env before running --live')
    os.environ['SECRETARY_PROMPT_LIVE']='1'
else:
    os.environ.pop('SECRETARY_PROMPT_LIVE',None)
report=ROOT/'tests_with_key'/'reports'/('prompt_sequence_live.json' if args.live else 'prompt_sequence_offline.json')
report.parent.mkdir(parents=True,exist_ok=True)
os.environ['SECRETARY_PROMPT_REPORT']=str(report)
if args.live:
    # Separate trace; never enable full prompt logging. The trace distinguishes
    # actual native tool calls from deterministic fallback.
    os.environ['SECRETARY_AGENT_TRACE']='1'
    os.environ['SECRETARY_TRACE_PROMPTS']='0'
    trace=report.with_suffix('.jsonl')
    trace.write_text('',encoding='utf-8')
    os.environ['SECRETARY_TRACE_FILE']=str(trace)
from tests_with_key.test_prompt_sequence import SecretaryPromptSequenceTests
suite=unittest.TestSuite([SecretaryPromptSequenceTests('test_supplied_12_prompts_in_one_chat')])
result=unittest.TextTestRunner(verbosity=2).run(suite)
passed=result.wasSuccessful()
if args.live:
    records=[json.loads(line) for line in trace.read_text(encoding='utf-8').splitlines() if line.strip()]
    calls=Counter(r.get('agent','unknown') for r in records if r.get('event')=='agent.tool_call.completed')
    fallbacks=Counter(r.get('agent','unknown') for r in records if r.get('event')=='agent.llm_fallback')
    verified=bool(calls)
    data=json.loads(report.read_text(encoding='utf-8')) if report.exists() else {
        'mode':'live_requested','passed':False,'prompt_passed':0,'prompt_total':12,'turns':[]
    }
    data.update(
        function_calling_verified=verified,
        successful_native_calls=dict(calls),
        fallbacks=dict(fallbacks),
    )
    data['passed'] = bool(passed and verified and data.get('prompt_passed') == data.get('prompt_total') == 12)
    report.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    print('Validated prompts:', data.get('prompt_passed'), '/', data.get('prompt_total'))
    print('Native calls:',dict(calls),'Fallbacks:',dict(fallbacks))
    if not verified: print('Cloud.ru Function Calling NOT verified; offline fallback is not a live pass.')
    passed=data['passed']
if report.exists(): print('Report:',report)
sys.exit(0 if passed else 1)
