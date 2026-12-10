"""Conservative multi incident GPU investigator evaluation harness.

Only locally authorised Operations API actions are used. The optional live mode
creates diagnostic reports; it never submits jobs or approves interventions.
Unknown data remain null. Expert adjudication, not incident heuristics, supplies
reference decisions. Neither synthetic claims nor recorded reports are labeled
as independent evidence.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

SCHEMA = 'investigator_incidents_v1'
CAPTURE_SCHEMA = 'investigator_capture_v1'
HEX24 = re.compile(r'^[a-f0-9]{24}$')
HEX_JOB_ID = re.compile(r'^[a-f0-9]{32}$')
SAFE_CODE = re.compile(r'^[A-Z][A-Z_0-9]{0,80}$')
VALID_DECISIONS = ('no_further_experiment', 'propose_experiments')
KNOWN_TYPES = ('v3', 'v4', 'v5')
FLAGGED = ('insufficient_evidence', 'contradicted', 'unsupported_comparison')
REVIEW_STATUSES = ('unreviewed', 'reviewed')
MAX_CASES = 20


def _now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + '\n', encoding='utf-8')


def _write_csv(path: Path, rows: list[dict], columns: list[str]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)


def _json_file(path: Path):
    if path.stat().st_size > 2_000_000:
        raise ValueError('Input JSON exceeds size limit')
    return json.loads(path.read_text(encoding='utf-8'))


def _check_id(value, title='incident ID'):
    if not isinstance(value, str) or not HEX24.fullmatch(value):
        raise ValueError(f'Invalid {title}')
    return value


def _review_template():
    return {'status': 'unreviewed', 'reviewer': None, 'evidence_refs': [],
            'expected_disposition': None, 'expected_decision': None,
            'expected_experiment_count': None,
            'acceptable_experiments': None,
            'notes': None}


def make_case(incident, *, provenance='operations_api_inventory'):
    iid = _check_id(incident.get('id'))
    code = incident.get('code')
    if not isinstance(code, str) or not SAFE_CODE.fullmatch(code):
        raise ValueError('Invalid incident code')
    return {'incident_id': iid, 'incident_code': code,
            'source': provenance, 'report_ids': {'v3': None, 'v4': None},
            'review': _review_template()}


def validate_manifest(manifest):
    if not isinstance(manifest, dict) or manifest.get('schema_version') != SCHEMA:
        raise ValueError('Invalid evaluation manifest schema')
    cases = manifest.get('cases')
    if not isinstance(cases, list) or not 1 <= len(cases) <= MAX_CASES:
        raise ValueError('Manifest must contain between 1 and 20 cases')
    seen = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ValueError('Invalid case')
        cid = _check_id(case.get('incident_id'))
        if cid in seen:
            raise ValueError('Duplicate incident ID')
        seen.add(cid)
        if not isinstance(case.get('incident_code'), str) or not SAFE_CODE.fullmatch(case['incident_code']):
            raise ValueError('Invalid incident category')
        if not isinstance(case.get('source'), str) or not case['source']:
            raise ValueError('Missing provenance')
        ids = case.get('report_ids')
        if not isinstance(ids, dict):
            raise ValueError('Missing report ID mapping')
        for version in ('v3', 'v4'):
            if ids.get(version) is not None:
                _check_id(ids[version], f'{version} report ID')
        review = case.get('review')
        if not isinstance(review, dict) or review.get('status') not in REVIEW_STATUSES:
            raise ValueError('Invalid review object')
        if review['status'] == 'reviewed':
            if not isinstance(review.get('reviewer'), str) or not review['reviewer'].strip():
                raise ValueError('Expert reviewed cases need reviewer name')
            if not isinstance(review.get('evidence_refs'), list) or not review['evidence_refs']:
                raise ValueError('Expert reviewed cases need evidence references')
            if not all(isinstance(s, str) and s.strip() for s in review['evidence_refs']):
                raise ValueError('Invalid evidence references')
            decision = review.get('expected_decision')
            if decision not in (None, *VALID_DECISIONS):
                raise ValueError('Invalid expected decision')
            n = review.get('expected_experiment_count')
            if n is not None and (type(n) is not int or not 0 <= n <= 10):
                raise ValueError('Invalid expected experiment count')
            if review.get('expected_disposition') is not None and not isinstance(review['expected_disposition'], str):
                raise ValueError('Invalid expected disposition')
            allowed = review.get('acceptable_experiments')
            if allowed is not None:
                if not isinstance(allowed, list) or len(allowed) > 10:
                    raise ValueError('Invalid acceptable experiment list')
                for e in allowed:
                    if not isinstance(e, dict) or set(e) != {'kind', 'value'} or not isinstance(e['kind'], str) or type(e['value']) is not int:
                        raise ValueError('Invalid acceptable experiment')
            if not any(review.get(k) is not None for k in ('expected_disposition', 'expected_decision', 'expected_experiment_count', 'acceptable_experiments')):
                raise ValueError('Reviewed case has no adjudicated target')
    return manifest


def _localhost_api(base):
    parsed = urllib.parse.urlsplit(base)
    if parsed.scheme != 'http' or parsed.hostname not in ('localhost', '127.0.0.1', '::1') or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in ('', '/'):
        raise ValueError('Only the local Operations API may be used')
    return base.rstrip('/')


def _key_from_env(env_name):
    if env_name not in ('ROBOTOPS_API_KEY', 'ROBOTOPS_EVAL_API_KEY'):
        raise ValueError('Only approved API credential environment variables may be used')
    key = os.environ.get(env_name, '')
    if len(key) < 16:
        raise ValueError(f'Set {env_name} in the current PowerShell session')
    return key


def _call_api(base, key, path, *, post=False, timeout=30):
    if not path.startswith('/') or '://' in path or '..' in path:
        raise ValueError('Invalid API path')
    request = urllib.request.Request(base + path, data=b'' if post else None,
                                     method='POST' if post else 'GET',
                                     headers={'X-API-Key': key, 'Accept': 'application/json'})
    started = time.perf_counter()
    # Do not honor proxy environment settings or redirects outside loopback.
    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
    with opener.open(request, timeout=timeout) as response:
        if int(response.headers.get('Content-Length', '0')) > 2_000_000:
            raise ValueError('Excessively large API reply')
        data = response.read(2_000_001)
    if len(data) > 2_000_000:
        raise ValueError('Excessively large API reply')
    payload = json.loads(data)
    if not isinstance(payload, dict):
        raise ValueError('Expected JSON object from API')
    return payload, round((time.perf_counter() - started) * 1000, 3)


def discover_cases(base, key, *, limit=100):
    if not 1 <= limit <= 1000:
        raise ValueError('Invalid inventory limit')
    payload, _ = _call_api(base, key, f'/v1/incidents?limit={limit}')
    incidents = payload.get('incidents') or []
    if not isinstance(incidents, list):
        raise ValueError('Invalid incident listing')
    candidates = []
    rejected = {'non_failed': 0, 'unavailable_job': 0, 'invalid_incident': 0}
    for incident in incidents:
        try:
            case = make_case(incident)
        except (ValueError, AttributeError):
            rejected['invalid_incident'] += 1
            continue
        job_id = incident.get('job_id')
        if not isinstance(job_id, str) or not HEX_JOB_ID.fullmatch(job_id):
            rejected['unavailable_job'] += 1
            continue
        try:
            job, _ = _call_api(base, key, '/v1/jobs/' + job_id)
        except (urllib.error.HTTPError, urllib.error.URLError):
            rejected['unavailable_job'] += 1
            continue
        if job.get('status') != 'failed':
            rejected['non_failed'] += 1
            continue
        candidates.append(case)
        if len(candidates) >= MAX_CASES:
            break
    return {'schema_version': SCHEMA, 'created_at_utc': _now(),
            'source': 'read_only_operations_api_inventory', 'cases': candidates,
            'inventory_counts': {'listed': len(incidents), 'eligible_failed': len(candidates), **rejected},
            'notice': 'The incident code is an automated heuristic, not expert ground truth. All reviews are unreviewed.'}


def _result_version(data, elapsed, version):
    trace = data.get('tool_trace')
    tools = [t.get('tool') for t in trace if isinstance(t, dict) and isinstance(t.get('tool'), str)] if isinstance(trace, list) else None
    experiments = data.get('experiments')
    sanitized_exps = None
    if isinstance(experiments, list):
        sanitized_exps = [
            {'kind': exp.get('kind'), 'value': exp.get('value')}
            for exp in experiments if isinstance(exp, dict) and isinstance(exp.get('kind'), str)
            and type(exp.get('value')) is int
        ]
    grounding = data.get('grounding') or {}
    facts = grounding.get('verified_facts') if isinstance(grounding, dict) else None
    return {'version': version, 'status': 'captured', 'report_id': data.get('id') if isinstance(data.get('id'), str) else None,
            'disposition': data.get('disposition'), 'decision': data.get('decision'),
            'tool_calls': len(trace) if isinstance(trace, list) else None,
            'tool_names': tools, 'experiments_proposed': len(experiments) if isinstance(experiments, list) else None,
            'experiments': sanitized_exps,
            'verified_facts': len(facts) if isinstance(facts, list) else None,
            'latency_ms': elapsed, 'tokens': None, 'audit_total': None, 'audit_flagged': None,
            'audit_latency_ms': None}


def _audit_result(audit, v4, elapsed):
    result = {**v4, 'version': 'v5', 'latency_ms': round((v4.get('latency_ms') or 0) + elapsed, 3), 'audit_latency_ms': elapsed}
    summary = audit.get('summary') or {}
    counts = summary.get('counts') or {}
    result['audit_total'] = summary.get('total')
    result['audit_flagged'] = sum(counts.get(c, 0) for c in FLAGGED)
    result['audit_counts'] = {c: counts.get(c) for c in FLAGGED}
    return result


def _api_exception(exc):
    # Never include response body, request headers, bearer credentials or raw URLs.
    if isinstance(exc, urllib.error.HTTPError):
        return f'HTTP_{exc.code}'
    return type(exc).__name__


def _route_set(base, key):
    """Detect v3 availability to avoid attributing missing routes to LLM failures."""
    try:
        data, _ = _call_api(base, key, '/openapi.json')
    except (urllib.error.HTTPError, urllib.error.URLError, ValueError, TimeoutError, OSError):
        return None
    paths = data.get('paths')
    return set(paths) if isinstance(paths, dict) else None


def capture_one(case, base, key, *, live=False, routes=None, timeout=240):
    iid = _check_id(case['incident_id'])
    result = {'schema_version': CAPTURE_SCHEMA, 'incident_id': iid, 'incident_code': case['incident_code'],
              'source': 'live_local_api' if live else 'stored_local_api', 'created_at_utc': _now(),
              'versions': {}}
    version_paths = {'v3': f'/v1/incidents/{iid}/agentic-investigate',
                     'v4': f'/v1/incidents/{iid}/grounded-investigate'}
    if live:
        for version, path in version_paths.items():
            if routes is not None and path not in routes:
                result['versions'][version] = {'version': version, 'status': 'route_unavailable', 'tokens': None}
                continue
            try:
                data, elapsed = _call_api(base, key, path, post=True, timeout=timeout)
                result['versions'][version] = _result_version(data, elapsed, version)
            except (urllib.error.HTTPError, urllib.error.URLError, ValueError, TimeoutError, OSError) as exc:
                result['versions'][version] = {'version': version, 'status': 'error', 'error': _api_exception(exc), 'tokens': None}
    else:
        result['versions']['v3'] = {'version': 'v3', 'status': 'not_exposed_by_api', 'tokens': None}
        v4_id = (case.get('report_ids') or {}).get('v4')
        if v4_id is not None:
            _check_id(v4_id, 'v4 report ID')
            try:
                data, elapsed = _call_api(base, key, f'/v1/agentic-grounding/{v4_id}', timeout=timeout)
                ground = data.get('grounding') or {}
                facts = ground.get('verified_facts') if isinstance(ground, dict) else None
                result['versions']['v4'] = {
                    'version': 'v4', 'status': 'partial_stored_grounding', 'report_id': v4_id,
                    'decision': data.get('decision'), 'verified_facts': len(facts) if isinstance(facts, list) else None,
                    'disposition': None, 'experiments': None, 'experiments_proposed': None,
                    'tool_calls': None, 'latency_ms': None, 'tokens': None}
            except (urllib.error.HTTPError, urllib.error.URLError, ValueError, TimeoutError, OSError) as exc:
                result['versions']['v4'] = {'version': 'v4', 'status': 'error', 'error': _api_exception(exc), 'tokens': None}
        else:
            result['versions']['v4'] = {'version': 'v4', 'status': 'missing_report_id', 'tokens': None}
    v4 = result['versions'].get('v4', {})
    v4_id = v4.get('report_id')
    if isinstance(v4_id, str) and HEX24.fullmatch(v4_id):
        try:
            path = f'/v1/agentic-grounding/{v4_id}/audit' if live else f'/v1/agentic-claim-audit/{v4_id}'
            audit, elapsed = _call_api(base, key, path, post=live, timeout=timeout)
            result['versions']['v5'] = _audit_result(audit, v4, elapsed) if live else {
                'version': 'v5', 'status': 'partial_stored_audit', 'report_id': v4_id,
                'decision': v4.get('decision'), 'verified_facts': v4.get('verified_facts'),
                'audit_total': (audit.get('summary') or {}).get('total'),
                'audit_flagged': sum((audit.get('summary') or {}).get('counts', {}).get(x, 0) for x in FLAGGED),
                'audit_latency_ms': None, 'latency_ms': None, 'tokens': None, 'tool_calls': None,
                'experiments_proposed': None, 'experiments': None, 'disposition': None}
        except (urllib.error.HTTPError, urllib.error.URLError, ValueError, TimeoutError, OSError) as exc:
            result['versions']['v5'] = {'version': 'v5', 'status': 'error', 'error': _api_exception(exc), 'tokens': None}
    else:
        result['versions']['v5'] = {'version': 'v5', 'status': 'no_v4_report', 'tokens': None}
    return result


def score_captures(manifest, captures):
    """Only reviewer adjudications count as reference labels. Unknown is not a failure."""
    validate_manifest(manifest)
    case_by_id = {c['incident_id']: c for c in manifest['cases']}
    rows = []
    tally = defaultdict(lambda: defaultdict(lambda: {'correct': 0, 'total': 0}))
    for capture in captures:
        if capture.get('schema_version') != CAPTURE_SCHEMA:
            raise ValueError('Unknown capture schema')
        iid = _check_id(capture.get('incident_id'))
        if iid not in case_by_id:
            raise ValueError('Capture not found in manifest')
        case = case_by_id[iid]
        reviewed = case['review']['status'] == 'reviewed'
        gold = case['review'] if reviewed else {}
        versions = capture.get('versions')
        if not isinstance(versions, dict):
            raise ValueError('Invalid version capture')
        for version in KNOWN_TYPES:
            entry = versions.get(version, {})
            if not isinstance(entry, dict):
                raise ValueError('Malformed version capture')
            status = entry.get('status', 'not_collected')
            row = {'incident_id': iid, 'incident_code': case['incident_code'], 'version': version,
                   'status': status, 'source': capture.get('source'), 'reviewed': reviewed,
                   'disposition': entry.get('disposition'), 'decision': entry.get('decision'),
                   'tool_calls': entry.get('tool_calls'), 'experiments_proposed': entry.get('experiments_proposed'),
                   'verified_facts': entry.get('verified_facts'), 'audit_total': entry.get('audit_total'),
                   'audit_flagged': entry.get('audit_flagged'), 'latency_ms': entry.get('latency_ms'),
                   'tokens': entry.get('tokens'), 'disposition_correct': None,
                   'decision_correct': None, 'experiment_count_correct': None,
                   'proposal_precision': None, 'error': entry.get('error')}
            if reviewed:
                for metric, truth_key, pred_key in (
                    ('disposition_correct', 'expected_disposition', 'disposition'),
                    ('decision_correct', 'expected_decision', 'decision'),
                    ('experiment_count_correct', 'expected_experiment_count', 'experiments_proposed'),
                ):
                    truth = gold.get(truth_key)
                    prediction = entry.get(pred_key)
                    if truth is not None and prediction is not None:
                        row[metric] = (truth == prediction)
                        tally[version][metric]['total'] += 1
                        tally[version][metric]['correct'] += int(row[metric])
                allowed = gold.get('acceptable_experiments')
                proposed = entry.get('experiments')
                if allowed is not None and proposed is not None:
                    matches = sum(p in allowed for p in proposed)
                    row['proposal_precision'] = round(matches / len(proposed), 4) if proposed else None
                    # Abstain for empty proposals, rather than call precision 100%.
            rows.append(row)
    summary = {'schema_version': 'investigator_scoring_v1', 'cases': len(case_by_id),
               'captured_incidents': len({c['incident_id'] for c in captures}),
               'reviewed_cases': sum(c['review']['status'] == 'reviewed' for c in manifest['cases']),
               'source': 'observed_local_api_or_recorded', 'version_metrics': {},
               'limitations': ['Unreviewed cases never contribute to accuracy denominators.',
                               'Incident classifications are automated hypotheses, not reference truth.',
                               'V5 inherits the V4 LLM investigation and adds an audit.',
                               'Audit flags do not measure correctness without human claim level labels.',
                               'Tool call counts and latency are recorded where observable; tokens are unavailable unless instrumented.',
                               'Case order and model load can confound version latency comparisons.',
                               'A successful remediation does not prove root cause or performance superiority.']}
    for version in KNOWN_TYPES:
        metrics = {}
        for name in ('disposition_correct', 'decision_correct', 'experiment_count_correct'):
            stat = tally[version][name]
            metrics[name] = {'correct': stat['correct'], 'evaluated': stat['total'],
                             'accuracy': round(stat['correct'] / stat['total'], 4) if stat['total'] else None}
        summary['version_metrics'][version] = metrics
    return summary, rows


def review_four_errors(predictions_path):
    """Report already inspected v5.2 errors. These do not count as new holdout tests."""
    expected = ('v3_frozen_010', 'v3_frozen_012', 'v3_frozen_029', 'v3_frozen_030')
    with predictions_path.open('r', encoding='utf-8', newline='') as stream:
        predictions = {r['id']: r for r in csv.DictReader(stream)}
    if not all(k in predictions for k in expected):
        raise ValueError('The expected four v5.2 frozen claims were not found')
    explanations = {
        'v3_frozen_010': 'The agent recognizes a recorded worker error but promotes a tentative mitigation explanation to an observation. Require an explicit observed consequence and preserve uncertainty.',
        'v3_frozen_012': 'CUDA allocation pressure is a plausible hypothesis for a CUDA allocation exception. Recognize qualified mechanism language, but do not infer a confirmed capacity limit.',
        'v3_frozen_029': 'Power use is not energy. A claimed reduction in power needs comparable power measurements for both executions and matching measurement windows.',
        'v3_frozen_030': 'Energy reduction requires comparable joules or energy per completed workload; successful execution and peak memory cannot establish it.'}
    rows = []
    for identifier in expected:
        record = predictions[identifier]
        rows.append({'id': identifier, 'claim': record['claim'], 'gold': record['gold'],
                     'predicted': record['predicted'], 'audit_code': record['audit_code'],
                     'previously_inspected': True, 'review_note': explanations[identifier]})
    return {'status': 'development_error_analysis_not_independent_validation', 'total': len(rows), 'rows': rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description='Review v5.2 errors and evaluate existing or new real GPU incidents')
    sub = parser.add_subparsers(dest='command', required=True)
    errors = sub.add_parser('review-errors', help='Analyze the four already inspected causal audit errors')
    errors.add_argument('--predictions', type=Path, default=Path('evaluation_results/causal_v52_frozen/predictions.csv'))
    errors.add_argument('--output', type=Path, default=Path('evaluation_results/investigator_eval/error_review.json'))
    inventory = sub.add_parser('discover', help='Read only discovery of actual failed incidents from local API')
    inventory.add_argument('--limit', type=int, default=100)
    for p in (inventory,):
        p.add_argument('--api-url', default='http://127.0.0.1:8000')
        p.add_argument('--api-key-env', default='ROBOTOPS_API_KEY')
    inventory.add_argument('--output', type=Path, default=Path('evaluation_results/investigator_eval/real_incidents.json'))
    for name in ('capture-stored', 'capture-live'):
        p = sub.add_parser(name, help='Read stored records or opt into live diagnostic investigations')
        p.add_argument('--manifest', type=Path, required=True)
        p.add_argument('--api-url', default='http://127.0.0.1:8000')
        p.add_argument('--api-key-env', default='ROBOTOPS_API_KEY')
        p.add_argument('--timeout', type=float, default=240)
        p.add_argument('--output', type=Path, default=Path('evaluation_results/investigator_eval/captures'))
        if name == 'capture-live':
            p.add_argument('--confirm-live', action='store_true')
    sc = sub.add_parser('score', help='Score archived captures only against user reviewed annotations')
    sc.add_argument('--manifest', type=Path, required=True)
    sc.add_argument('--captures', type=Path, required=True)
    sc.add_argument('--output', type=Path, default=Path('evaluation_results/investigator_eval/scored'))
    args = parser.parse_args(argv)
    if args.command == 'review-errors':
        result = review_four_errors(args.predictions)
        _write_json(args.output, result)
        print('Reviewed four already inspected errors:', args.output)
    elif args.command == 'discover':
        base = _localhost_api(args.api_url)
        result = discover_cases(base, _key_from_env(args.api_key_env), limit=args.limit)
        _write_json(args.output, result)
        print('Eligible recorded failed incidents:', len(result['cases']), '| manifest:', args.output)
        if not result['cases']:
            print('No eligible failed incidents available; no examples were manufactured.')
    elif args.command in ('capture-stored', 'capture-live'):
        live = args.command == 'capture-live'
        if live and not args.confirm_live:
            parser.error('Live mode creates LLM reports and requires --confirm-live')
        if not 1 <= args.timeout <= 600:
            parser.error('Timeout must be between 1 and 600 seconds')
        manifest = validate_manifest(_json_file(args.manifest))
        base = _localhost_api(args.api_url)
        key = _key_from_env(args.api_key_env)
        routes = _route_set(base, key) if live else None
        args.output.mkdir(parents=True, exist_ok=True)
        for case in manifest['cases']:
            outfile = args.output / (case['incident_id'] + '.json')
            if outfile.exists():
                print('Already exists, left unchanged:', outfile)
                continue
            capture = capture_one(case, base, key, live=live, routes=routes, timeout=args.timeout)
            _write_json(outfile, capture)
            print('Captured:', case['incident_id'], '|', outfile)
    elif args.command == 'score':
        manifest = validate_manifest(_json_file(args.manifest))
        caps = []
        seen = set()
        for p in sorted(args.captures.glob('*.json')):
            c = _json_file(p)
            cid = _check_id(c.get('incident_id'))
            if cid in seen:
                raise ValueError('Duplicate capture for incident')
            seen.add(cid)
            caps.append(c)
        summary, rows = score_captures(manifest, caps)
        _write_json(args.output / 'summary.json', summary)
        columns = ['incident_id', 'incident_code', 'version', 'source', 'status', 'reviewed',
                   'disposition', 'decision', 'tool_calls', 'experiments_proposed', 'verified_facts',
                   'audit_total', 'audit_flagged', 'latency_ms', 'tokens', 'disposition_correct',
                   'decision_correct', 'experiment_count_correct', 'proposal_precision', 'error']
        _write_csv(args.output / 'cases.csv', rows, columns)
        print('Scored captures:', len(caps), '| reviewed cases:', summary['reviewed_cases'])
        print('Report:', args.output / 'summary.json')


if __name__ == '__main__':
    main()
