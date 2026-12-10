"""New provisional evaluation corpus and backwards compatibility; CPU only."""
from __future__ import annotations

import json
from pathlib import Path

from robotics_ai_ops.audit_benchmark import evaluate_corpus, validate_dataset
from robotics_ai_ops.causal_claim_audit import AUDIT_VERSION

ROOT = Path(__file__).resolve().parents[1] / 'benchmarks'


def test_original_dataset_unchanged_and_supported():
    p = validate_dataset(json.loads((ROOT / 'causal_claims_v1.json').read_text(encoding='utf-8')))
    assert p['dataset_version'] == 'causal_claims_v1'
    assert len(p['items']) == 50
    assert {i['split'] for i in p['items']} == {'development', 'holdout'}


def test_v2_original_examples_are_calibration_only():
    p = validate_dataset(json.loads((ROOT / 'causal_claims_v2.json').read_text(encoding='utf-8')))
    assert p['dataset_version'] == 'causal_claims_v2'
    assert len(p['items']) == 75
    calibration = [i for i in p['items'] if i['split'] == 'calibration']
    holdout = [i for i in p['items'] if i['split'] == 'holdout']
    assert len(calibration) == 50
    assert len(holdout) == 25
    assert all(i['id'].startswith('claim_') for i in calibration)
    assert all(i['id'].startswith('v2_new_') for i in holdout)
    assert all(sum(i['gold'] == category for i in holdout) == 5 for category in (
        'observed','supported_hypothesis','insufficient_evidence','contradicted','unsupported_comparison'))


def test_v2_metrics_are_finite_and_prediction_ids_match():
    p = json.loads((ROOT / 'causal_claims_v2.json').read_text(encoding='utf-8'))
    result = evaluate_corpus(p, split='holdout')
    assert result['benchmark_version'] == 'audit_eval_v2'
    assert result['audit_version'] == AUDIT_VERSION
    assert result['multiclass']['total'] == 25
    assert len(result['predictions']) == 25
    assert {r['id'] for r in result['predictions']} == {r['id'] for r in p['items'] if r['split'] == 'holdout'}
    assert 0 <= result['multiclass']['accuracy'] <= 1
    assert 0 <= result['flagged_binary']['false_positive_rate'] <= 1


def test_v2_rejects_reuse_of_development_label():
    p = json.loads((ROOT / 'causal_claims_v2.json').read_text(encoding='utf-8'))
    p['items'][0]['split'] = 'development'
    try:
        validate_dataset(p)
    except ValueError:
        pass
    else:
        raise AssertionError('V2 should distinguish calibration from fresh holdout')
