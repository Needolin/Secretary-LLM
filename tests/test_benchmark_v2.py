import json
import hashlib
import unittest
from pathlib import Path
from evaluation.run_benchmark import _aggregate_cases, _load_dataset
from tests_with_key.run_live_adversarial import _check_one
from Application.Database.model_settings import MODEL_OPTIONS

ROOT=Path(__file__).resolve().parents[1]

class BenchmarkV2Tests(unittest.TestCase):
    def test_external_source_identifiers_and_hashes(self):
        cases=_load_dataset(ROOT/'evaluation/benchmark_scenarios.json',None)
        rows=(ROOT/'evaluation/sources/nvidia_validation.jsonl').read_text(encoding='utf-8').splitlines()
        self.assertEqual(len(rows),128)
        n=0
        for c in cases:
            source=c['source']
            if source.get('dataset','').startswith('NVIDIA'):
                row=rows[source['row_index_0_based']]
                self.assertEqual(hashlib.sha256(row.encode()).hexdigest(),source['sha256'])
                n+=1
        self.assertEqual(n,109)

    def test_window_accepts_any_legal_start_but_rejects_wrong_duration(self):
        check={'kind':'event_window','title':'Example','item_type':'event','day_index':0,'min_start':600,'max_end':720,'duration':30}
        e={'title':'Example','type':'event','day_index':0,'start_time_in_minutes':630,'end_time_in_minutes':660}
        self.assertTrue(_check_one(check,[],[e])[0])
        self.assertFalse(_check_one(check,[],[dict(e,end_time_in_minutes=661)])[0])

    def test_cqe_calculation_and_missing_or_zero_tariff(self):
        def case(category, passed=True, usage=True, not_run=False):
            return dict(id=category,category=category,passed=passed,expected_turn_count=1,expected_state_checks=1,
                        state_checks=[{'passed':passed}],not_run=not_run,
                        turns=[{'passed':passed,'trace_summary':{'token_usage':{'input_tokens':1000000,'output_tokens':1000000,'model_calls':1,'complete_usage_calls':int(usage),'calls_with_usage':int(usage)}}}])
        def aggregate(cases, index):
            return _aggregate_cases(cases,model_id=MODEL_OPTIONS[index]['id'],perplexity=None,judge_model=None,unit_tests=None)['quality_metrics']
        q=aggregate([case('simple'),case('adversarial',False)],0)
        self.assertEqual(q['TSR_valid_scenario_percent'],100)
        self.assertEqual(q['RSR_adversarial_percent'],0)
        self.assertEqual(q['SCA_state_check_accuracy_percent'],50)
        self.assertAlmostEqual(q['CQE_passed_cases_per_rub'],1/(2*(12.2+12.2)),places=6)
        self.assertIsNone(aggregate([case('simple',usage=False)],0)['CQE_passed_cases_per_rub'])
        self.assertEqual(aggregate([case('simple')],4)['CQE_status'],'zero_tariff')
        self.assertIsNone(aggregate([case('simple',not_run=True)],0)['CQE_passed_cases_per_rub'])
