"""Replay the unchanged corpus without any Cloud.ru calls. System logic, not LLM quality."""
from __future__ import annotations
import argparse
import json
from collections import defaultdict
from pathlib import Path
import tempfile
from unittest.mock import patch
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from Application.Agents.OrchestratorAgent.Agent import OrchestratorAgent
from tests_with_key.run_live_adversarial import _run_case

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,default=ROOT/"evaluation/benchmark_extended_v4.json")
    parser.add_argument("--output",type=Path,default=ROOT/"evaluation/offline_v4_validation.json")
    args=parser.parse_args()
    cases=json.loads(args.dataset.read_text(encoding="utf-8"))["cases"]
    stats=defaultdict(lambda:{"cases":0,"completed_turns":0,"offline_pass":0})
    results=[]
    with tempfile.TemporaryDirectory() as temp, patch.object(OrchestratorAgent,"_get_intent_parser",side_effect=RuntimeError("Offline: LLM route unavailable.")):
        trace=Path(temp)/"trace.jsonl"
        trace.touch()
        for i,c in enumerate(cases,1):
            r=_run_case(c,index=i,total=len(cases),trace_path=trace,trace_prompts=False,offline=True)
            stats[c["category"]]["cases"]+=1
            stats[c["category"]]["completed_turns"]+=len(r.get("turns",[]))
            stats[c["category"]]["offline_pass"]+=bool(r.get("passed"))
            results.append(r)
            print(f"{i:3}/{len(cases)} {c['id']} {'PASS' if r.get('passed') else 'FAIL'}")
    partitions={}
    for label, rows in (("legacy_210",[r for r in results if not r["id"].startswith("challenge_")]),("challenge_v4",[r for r in results if r["id"].startswith("challenge_")])):
        if rows:
            partitions[label]={"total":len(rows),"passed":sum(bool(r.get("passed")) for r in rows),"category":{cat:{"total":sum(r.get("category")==cat for r in rows),"passed":sum(r.get("category")==cat and bool(r.get("passed")) for r in rows)} for cat in stats}}
    report={"dataset":args.dataset.name,"partitions":partitions,"mode":"offline_no_llm; validates execution, NOT model quality",
            "categories":dict(stats),
            "passed_cases":sum(bool(r.get("passed")) for r in results),
            "total_cases":len(results),
            "runner_errors":[r["id"] for r in results if r.get("runner_error")],
            "llm_unavailable_cases":[r["id"] for r in results if r.get("infrastructure_error")],
            "failed_cases":[{"id":r["id"],"checks":r.get("failed_checks",[])} for r in results if not r.get("passed")]}
    path=args.output
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print(path)
    return 0
if __name__=="__main__":
    raise SystemExit(main())
