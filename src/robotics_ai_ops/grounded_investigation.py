"""Versioned, evidence checked LLM investigations with advisory experiment gating.

This path never submits work or approves proposals. Approved experiments still
use the original AgenticLedger.approve operator boundary and job idempotency.
"""
from __future__ import annotations

import json
import sqlite3
import time

from .agent_bridge_client import BridgeError, infer_gpu_agent_bridge
from .agentic_diagnostics import (_bundle, _previous_plan, _validate_report,
                                  AgenticError)
from .ops_diagnostics import classify


_ALLOWED_STATES = {"ELIGIBLE_FOR_POLICY_REVIEW", "MANUAL_OR_OBSERVATION", "ALREADY_VERIFIED",
                   "EXISTING_REMEDIATION", "ALREADY_OBSERVED", "REJECTED_DUPLICATE",
                   "REJECTED_INCONSISTENT", "REJECTED_PARAMETER"}


def _checks(report, *, job, plan):
    """Revalidate model experiment submissions independently of the remote bridge."""
    proposals = report["experiments"]
    checks = report.get("experiment_checks")
    if not isinstance(checks, list) or len(checks) != len(proposals):
        raise AgenticError("Missing experiment checks")
    approved = []
    audit = []
    seen = set()
    params = job.get("parameters") or {}
    for exp, check in zip(proposals, checks):
        if (not isinstance(check, dict) or set(check) != {"kind", "value", "status", "reason"}
                or (check["kind"], check["value"]) != (exp["kind"], exp["value"])
                or check["status"] not in _ALLOWED_STATES or not isinstance(check["reason"], str)
                or len(check["reason"]) > 240):
            raise AgenticError("Malformed experiment assessment")
        kind, value = exp["kind"], exp["value"]
        status = check["status"]
        signature = (kind, value)
        if signature in seen:
            status = "REJECTED_DUPLICATE"
        seen.add(signature)
        if kind == "batch" and (type(value) is not int or not 1 <= value <= 32
                                 or value == params.get("batch")):
            status = "REJECTED_PARAMETER"
        elif kind == "workers" and (type(value) is not int or not 0 <= value <= 8
                                     or value == params.get("workers")):
            status = "REJECTED_PARAMETER"
        elif kind not in {"batch", "workers"}:
            status = "MANUAL_OR_OBSERVATION" if status == "ELIGIBLE_FOR_POLICY_REVIEW" else status
        if plan is not None:
            status = "EXISTING_REMEDIATION" if status == "ELIGIBLE_FOR_POLICY_REVIEW" else status
        entry = {**check, "status": status}
        audit.append(entry)
        if status == "ELIGIBLE_FOR_POLICY_REVIEW" or (status == "MANUAL_OR_OBSERVATION" and kind in {"docker_shm", "observe"}):
            approved.append(exp)
    return approved, audit


def _validate_grounding(grounding, *, job, plan):
    if not isinstance(grounding, dict) or set(grounding) != {
        "verified_facts", "evidence_reference_count", "limitations"}:
        raise AgenticError("Invalid evidence grounding format")
    facts = grounding["verified_facts"]
    if not isinstance(facts, list) or not 1 <= len(facts) <= 8:
        raise AgenticError("No citation checked evidence")
    verified = []
    for fact in facts:
        if not isinstance(fact, dict) or set(fact) != {"citation", "value", "source"}:
            raise AgenticError("Invalid evidence fact")
        citation, value = fact["citation"], fact["value"]
        if not isinstance(citation, str) or "#" not in citation:
            raise AgenticError("Invalid evidence reference")
        ref, path = citation.split("#", 1)
        if ref.startswith("job:"):
            if ref != "job:" + job["id"].lower():
                raise AgenticError("Evidence from another Operations job")
            record = job
        elif ref.startswith("plan:"):
            if plan is None or ref != "plan:" + plan["id"].lower():
                raise AgenticError("Evidence from another remediation")
            record = plan
        elif ref.startswith("run:"):
            # The host evidence adapter already checked the run ID against its
            # MLflow search allowlist. It remains externally sourced evidence.
            if not isinstance(value, (str, int, float, bool)) or len(ref) > 85:
                raise AgenticError("Invalid MLflow evidence value")
            verified.append(fact)
            continue
        else:
            raise AgenticError("Unknown evidence reference type")
        for part in path.split("."):
            if not isinstance(record, dict) or part not in record:
                raise AgenticError("Evidence field not present in the stored record")
            record = record[part]
        if record != value or type(record) is not type(value):
            raise AgenticError("Evidence value differs from stored record")
        verified.append(fact)
    return {**grounding, "verified_facts": verified,
            "limitations": "Recorded values checked; natural language causal claims remain hypotheses."}


def _save_grounding(ledger, report_id, decision, grounding, checks):
    with ledger.connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS agentic_grounding_v4 (
          report_id TEXT PRIMARY KEY, created_at REAL NOT NULL, decision TEXT NOT NULL,
          grounding_json TEXT NOT NULL, experiment_checks_json TEXT NOT NULL)""")
        db.execute("""INSERT INTO agentic_grounding_v4 VALUES(?,?,?,?,?)""",
                   (report_id, time.time(), decision, json.dumps(grounding), json.dumps(checks)))
        db.commit()


def retrieve_grounding(ledger, report_id):
    with ledger.connect() as db:
        db.execute("""CREATE TABLE IF NOT EXISTS agentic_grounding_v4 (
          report_id TEXT PRIMARY KEY, created_at REAL NOT NULL, decision TEXT NOT NULL,
          grounding_json TEXT NOT NULL, experiment_checks_json TEXT NOT NULL)""")
        row = db.execute("SELECT * FROM agentic_grounding_v4 WHERE report_id=?", (report_id,)).fetchone()
    if row is None:
        return None
    return {"report_id": report_id, "created_at": row["created_at"],
            "decision": row["decision"], "grounding": json.loads(row["grounding_json"]),
            "experiment_checks": json.loads(row["experiment_checks_json"])}


def investigate_grounded(*, incident_id, incidents, store, remediations, catalog,
                         ledger, model, url, token, infer=None):
    incident = incidents.get(incident_id)
    if not incident:
        raise AgenticError("Unknown incident")
    job = store.get(incident["job_id"])
    if not job:
        raise AgenticError("Incident job missing")
    finding = classify(job, time.time())
    if job["status"] != "failed" or not finding or finding.code != incident["code"]:
        raise AgenticError("Recorded incident is not supported by the current failed job")
    if not model or len(model) > 80:
        raise AgenticError("Configure a local GPU agent model")
    plan = _previous_plan(remediations, incident_id)
    bundle = _bundle(incident, job, store, plan)
    if plan and bundle["prior_remediation"] is not None:
        bundle["prior_remediation"].update({"id": plan["id"],
            "candidate_job_id": plan.get("candidate_job_id")})
    if infer is None:
        try:
            result = infer_gpu_agent_bridge(bundle, model=model, url=url, token=token,
                                            path="/v4/investigate")
        except BridgeError as exc:
            raise AgenticError(str(exc)) from exc
    else:
        result = infer(bundle, model=model)
    if not isinstance(result, dict) or set(result) != {
            "summary", "hypotheses", "experiments", "tool_trace", "decision",
            "grounding", "experiment_checks"}:
        raise AgenticError("Invalid citation checked agent response")
    _validate_report({k: result[k] for k in ("summary", "hypotheses", "experiments", "tool_trace")})
    if result["decision"] not in {"no_further_experiment", "propose_experiments"}:
        raise AgenticError("Invalid agent decision")
    if (result["decision"] == "no_further_experiment") != (not result["experiments"]):
        raise AgenticError("Agent decision contradicts its experiments")
    grounding = _validate_grounding(result["grounding"], job=job, plan=plan)
    safe_experiments, checks = _checks(result, job=job, plan=plan)
    stored = ledger.save(incident_id, job, model, {
        "summary": result["summary"], "hypotheses": result["hypotheses"],
        "experiments": safe_experiments, "tool_trace": result["tool_trace"]}, plan)
    _save_grounding(ledger, stored["id"], result["decision"], grounding, checks)
    return {**stored, "decision": result["decision"], "grounding": grounding,
            "experiment_checks": checks}
