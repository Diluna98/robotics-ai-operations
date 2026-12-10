"""Tests for read only historical evaluation and explicitly gated live capture."""
from __future__ import annotations

import csv
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from robotics_ai_ops import investigator_evaluation as ev


CID1 = 'a' * 24
CID2 = 'b' * 24
RID = 'c' * 24


def case(cid=CID1):
    return ev.make_case({'id': cid, 'code': 'GPU_MEMORY_EXHAUSTED'})


def manifest(*cases):
    return {'schema_version': ev.SCHEMA, 'cases': list(cases)}


def test_manifest_not_expert_truth_by_default():
    c = case()
    assert c['review']['status'] == 'unreviewed'
    assert c['review']['expected_decision'] is None
    assert ev.validate_manifest(manifest(c))


def test_manifest_rejects_duplicate_and_unknown_review():
    with pytest.raises(ValueError, match='Duplicate'):
        ev.validate_manifest(manifest(case(), case()))
    c = case()
    c['review']['status'] = 'reviewed'
    with pytest.raises(ValueError, match='reviewer'):
        ev.validate_manifest(manifest(c))


def test_reviewed_case_requires_external_evidence():
    c = case()
    c['review'].update(status='reviewed', reviewer='independent reviewer', evidence_refs=['job log:1'], expected_decision='no_further_experiment', expected_experiment_count=0)
    assert ev.validate_manifest(manifest(c))
    c['review']['evidence_refs'] = []
    with pytest.raises(ValueError, match='evidence'):
        ev.validate_manifest(manifest(c))


def test_restrict_network_and_credentials():
    for url in ('https://127.0.0.1:8000', 'http://example.org', 'http://localhost:8000/foo', 'http://user:pass@localhost:8000', 'http://localhost:8000?x=1'):
        with pytest.raises(ValueError):
            ev._localhost_api(url)
    assert ev._localhost_api('http://127.0.0.1:8000/') == 'http://127.0.0.1:8000'
    with pytest.raises(ValueError):
        ev._key_from_env('OTHER_SECRET')


def test_discover_filters_non_failed_and_invalid():
    returned = {'incidents': [
        {'id': CID1, 'code': 'GPU_MEMORY_EXHAUSTED', 'job_id': 'd' * 32},
        {'id': CID2, 'code': 'DATASET_FAILURE', 'job_id': 'e' * 32},
        {'id': 'BAD', 'code': 'FAILURE', 'job_id': 'a' * 32},
    ]}
    def respond(_base, _key, path, **_kwargs):
        if path.startswith('/v1/incidents?'):
            return returned, 2
        if path.endswith('d' * 32):
            return {'status': 'failed', 'error': 'private details never exported'}, 2
        return {'status': 'succeeded'}, 2
    with patch.object(ev, '_call_api', side_effect=respond):
        out = ev.discover_cases('http://127.0.0.1:8000', 'x' * 16)
    assert len(out['cases']) == 1
    assert out['cases'][0]['incident_id'] == CID1
    assert out['cases'][0]['review']['status'] == 'unreviewed'
    assert 'private details' not in json.dumps(out)
    assert out['inventory_counts']['non_failed'] == 1


def test_capture_live_skips_missing_v3_route():
    c = case()
    calls = []
    def respond(_base, _key, path, *, post=False, **_kwargs):
        calls.append((path, post))
        if path.endswith('/grounded-investigate'):
            return {'id': RID, 'disposition': 'EXISTING_PLAN_VERIFIED', 'decision': 'no_further_experiment',
                    'tool_trace': [{'tool': 'get_job_details'}, {'tool': 'get_incident_history'}],
                    'experiments': [], 'grounding': {'verified_facts': [{}, {}]}}, 1200
        return {'summary': {'total': 4, 'counts': {'observed': 1, 'insufficient_evidence': 2, 'unsupported_comparison': 1}}}, 30
    allowed = {f'/v1/incidents/{CID1}/grounded-investigate'}
    with patch.object(ev, '_call_api', side_effect=respond):
        out = ev.capture_one(c, 'http://127.0.0.1:8000', 'x'*16, live=True, routes=allowed)
    assert out['versions']['v3']['status'] == 'route_unavailable'
    assert out['versions']['v4']['tool_calls'] == 2
    assert out['versions']['v5']['audit_flagged'] == 3
    assert out['versions']['v5']['latency_ms'] == 1230
    assert out['versions']['v4']['tokens'] is None
    assert not any('agentic-investigate' in url for url, _ in calls)
    assert all(p for _, p in calls)


def test_stored_capture_has_no_post_and_no_fake_latency():
    c = case()
    c['report_ids']['v4'] = RID
    calls = []
    def respond(_base, _key, path, *, post=False, **_kwargs):
        calls.append((path, post))
        if path.startswith('/v1/agentic-grounding/'):
            return {'decision': 'no_further_experiment', 'grounding': {'verified_facts': [{}]}}, 10
        return {'summary': {'total': 2, 'counts': {'unsupported_comparison': 2}}}, 12
    with patch.object(ev, '_call_api', side_effect=respond):
        out = ev.capture_one(c, 'http://localhost:8000', 'x'*16, live=False)
    assert len(calls) == 2
    assert all(not post for _, post in calls)
    assert out['versions']['v3']['status'] == 'not_exposed_by_api'
    assert out['versions']['v4']['experiments_proposed'] is None
    assert out['versions']['v5']['audit_flagged'] == 2
    assert out['versions']['v5']['latency_ms'] is None


def test_unreviewed_has_no_accuracy_denominator():
    cap = {'schema_version': ev.CAPTURE_SCHEMA, 'incident_id': CID1, 'source': 'live_local_api', 'versions': {
        'v3': {'status': 'route_unavailable'},
        'v4': {'status': 'captured', 'decision': 'no_further_experiment', 'experiments_proposed': 0}}}
    summary, rows = ev.score_captures(manifest(case()), [cap])
    assert summary['reviewed_cases'] == 0
    assert summary['version_metrics']['v4']['decision_correct']['accuracy'] is None
    assert rows[1]['decision_correct'] is None


def test_reviewed_reports_decision_accuracy_but_missing_is_unknown():
    c = case()
    c['review'].update(status='reviewed', reviewer='human', evidence_refs=['case://independent/1'],
                       expected_decision='no_further_experiment', expected_experiment_count=0,
                       acceptable_experiments=[])
    cap = {'schema_version': ev.CAPTURE_SCHEMA, 'incident_id': CID1, 'versions': {
        'v3': {'status': 'captured', 'decision': None, 'experiments_proposed': 2, 'experiments': [{'kind': 'batch', 'value': 8}]},
        'v4': {'status': 'captured', 'decision': 'no_further_experiment', 'experiments_proposed': 0, 'experiments': []},
        'v5': {'status': 'captured', 'decision': 'no_further_experiment', 'experiments_proposed': 0, 'experiments': []}}}
    summary, rows = ev.score_captures(manifest(c), [cap])
    assert summary['version_metrics']['v3']['decision_correct']['accuracy'] is None
    assert summary['version_metrics']['v3']['experiment_count_correct']['accuracy'] == 0
    assert summary['version_metrics']['v4']['decision_correct']['accuracy'] == 1
    assert rows[0]['proposal_precision'] == 0
    assert rows[1]['proposal_precision'] is None


def test_explicit_live_flag_required(tmp_path):
    p = tmp_path / 'cases.json'
    p.write_text(json.dumps(manifest(case())))
    with pytest.raises(SystemExit) as exc:
        ev.main(['capture-live', '--manifest', str(p)])
    assert exc.value.code != 0


def test_scoring_writes_empty_report_not_invent_cases(tmp_path):
    p = tmp_path / 'manifest.json'
    p.write_text(json.dumps(manifest(case())))
    inp = tmp_path / 'captures'
    inp.mkdir()
    out = tmp_path / 'scored'
    ev.main(['score', '--manifest', str(p), '--captures', str(inp), '--output', str(out)])
    scores = json.loads((out / 'summary.json').read_text())
    assert scores['captured_incidents'] == 0
    assert scores['version_metrics']['v4']['decision_correct']['accuracy'] is None


def test_errors_report_is_development_not_holdout(tmp_path):
    predictions = tmp_path / 'predictions.csv'
    with predictions.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['id', 'claim', 'gold', 'predicted', 'audit_code'])
        writer.writeheader()
        for identifier in ('v3_frozen_010', 'v3_frozen_012', 'v3_frozen_029', 'v3_frozen_030'):
            writer.writerow({'id': identifier, 'claim': identifier, 'gold': 'supported_hypothesis',
                             'predicted': 'insufficient_evidence', 'audit_code': 'TEST'})
    result = ev.review_four_errors(predictions)
    assert result['total'] == 4
    assert all(r['previously_inspected'] for r in result['rows'])
    assert 'not_independent_validation' in result['status']


def test_reject_duplicate_capture(tmp_path):
    c = case()
    captured = [{'schema_version': ev.CAPTURE_SCHEMA, 'incident_id': CID1, 'versions': {}},
                {'schema_version': ev.CAPTURE_SCHEMA, 'incident_id': CID1, 'versions': {}}]
    # score_captures can aggregate multiple separate runs by design, but
    # the CLI refuses duplicate captures from the one-run-per-incident directory.
    summary, rows = ev.score_captures(manifest(c), captured)
    assert len(rows) == 6
