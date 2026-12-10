"""Evidence-seeking GPU agent investigations and operator-controlled experiments.

LLM reasoning is unconstrained by an incident-to-remediation lookup table.
Execution is constrained by parameter bounds, trusted assets, provenance,
operator authentication (in API), and idempotent queued job submission.
"""
from __future__ import annotations

import hashlib
import math
import json
import os
import re
import sqlite3
import time
import uuid
from pathlib import Path

from .agent_bridge_client import BridgeError, infer_gpu_agent_bridge
from .ops_diagnostics import classify
from .artifacts import committed_artifact_dir


class AgenticError(ValueError):
    pass


def _short(value, limit=210):
    if not isinstance(value, str):
        raise AgenticError("Invalid investigator text")
    s = value.replace("\r", " ").replace("\n", " ")[:limit]
    s = re.sub(r"(?i)(api[_-]?key|token|password|secret)\s*[:=]\s*\S+", r"\1=[REDACTED]", s)
    s = re.sub(r"(?i)bearer\s+\S+", "Bearer [REDACTED]", s)
    return s


def _previous_plan(remediations, incident_id):
    # Query the complete durable ledger, not the most recent 100 records.
    with remediations.connect() as db:
        row = db.execute("SELECT id FROM remediation_plans WHERE incident_id=? ORDER BY created_at DESC LIMIT 1",
                         (incident_id,)).fetchone()
    return remediations.get(row["id"]) if row else None


def _bundle(incident, job, store, plan):
    params = {k: v for k, v in (job.get("parameters") or {}).items()
              if k in {"batch", "workers", "imgsz", "device"}}
    events = store.events(job["id"])[-10:]
    return {
        "incident_id": incident["id"], "job_id": job["id"],
        "incident_code": _short(incident["code"], 90),
        "error_excerpt": _short(incident.get("evidence", "") or "Unavailable", 240),
        "job": {"kind": job["kind"], "status": job["status"],
                "attempts": job["attempts"], "parameters": params},
        "events": [{"event": _short(e["event"], 45),
                    "details": _short(e["details"], 130),
                    "occurred_at": e["occurred_at"]} for e in events],
        "prior_remediation": ({"state": plan["state"],
             "candidate_parameters": plan["candidate_parameters"],
             "verification_note": _short(plan.get("verification_note") or "Not verified", 180)}
             if plan else None),
    }


def _validate_report(result):
    if not isinstance(result, dict) or set(result) != {"summary", "hypotheses", "experiments", "tool_trace"}:
        raise AgenticError("Invalid agent response format")
    if not isinstance(result["summary"], str) or not 1 <= len(result["summary"].strip()) <= 210:
        raise AgenticError("Invalid diagnosis summary")
    hypotheses, experiments, trace = result["hypotheses"], result["experiments"], result["tool_trace"]
    if not isinstance(hypotheses, list) or not 1 <= len(hypotheses) <= 3:
        raise AgenticError("Invalid hypotheses")
    for h in hypotheses:
        if not isinstance(h, dict) or set(h) != {"cause", "support", "uncertainty"} or not all(
            isinstance(h[k], str) and 1 <= len(h[k].strip()) <= 210 for k in h):
            raise AgenticError("Invalid hypothesis evidence")
    if not isinstance(experiments, list) or len(experiments) > 3:
        raise AgenticError("Invalid experiments")
    for e in experiments:
        if not isinstance(e, dict) or set(e) != {"kind", "value", "rationale", "success_criterion"}:
            raise AgenticError("Invalid experiment structure")
        if e["kind"] not in {"workers", "batch", "docker_shm", "observe"}:
            raise AgenticError("Unknown experiment type")
        if any(not isinstance(e[k], str) or not 1 <= len(e[k].strip()) <= 210
               for k in ("rationale", "success_criterion")):
            raise AgenticError("Invalid experiment explanation")
        if e["kind"] == "observe":
            if e["value"] is not None:
                raise AgenticError("Observation has no parameter")
        elif type(e["value"]) is not int or not 0 <= e["value"] <= 4096:
            raise AgenticError("Experiment parameter out of bounds")
    if not isinstance(trace, list) or len(trace) > 8:
        raise AgenticError("Invalid tool trace")
    tools = {"get_job_configuration", "get_job_events", "get_prior_remediation", "read_gpu_telemetry", "read_gpu_processes",
             "get_job_details", "get_incident_history", "search_mlflow_runs", "compare_mlflow_runs", "inspect_runtime_resources"}
    for item in trace:
        if not isinstance(item, dict) or set(item) != {"tool", "source"} or item["tool"] not in tools or item["source"] not in {"historical_record", "live_snapshot", "operations_record", "mlflow_record", "runtime_snapshot"}:
            raise AgenticError("Invalid tool provenance")
    return result


def _eligibility(experiment, job, existing):
    if existing is not None:
        # Never propose an additional job while an earlier remediation exists.
        return "EXISTING_REMEDIATION"
    kind, value = experiment["kind"], experiment["value"]
    if kind not in {"workers", "batch"}:
        return "MANUAL_REVIEW_ONLY"
    params = job.get("parameters") or {}
    if job["kind"] != "yolo_val" or params.get("device") != "0":
        return "MANUAL_REVIEW_ONLY"
    if kind == "batch":
        old = params.get("batch")
        if type(old) is int and 1 <= value < old <= 32:
            return "AWAITING_OPERATOR"
    if kind == "workers":
        old = params.get("workers")
        if old is None and value == 0:
            # The original job omitted workers. Zero removes subprocesses
            # without assuming a specific Ultralytics default.
            return "AWAITING_OPERATOR"
        if type(old) is int and 0 <= value < old <= 8:
            return "AWAITING_OPERATOR"
    return "MANUAL_REVIEW_ONLY"


class AgenticLedger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS agentic_reports (
              id TEXT PRIMARY KEY, incident_id TEXT NOT NULL, job_id TEXT NOT NULL,
              created_at REAL NOT NULL, model TEXT NOT NULL, summary TEXT NOT NULL,
              hypotheses_json TEXT NOT NULL, trace_json TEXT NOT NULL,
              existing_plan_id TEXT, disposition TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS agentic_experiments (
              id TEXT PRIMARY KEY, report_id TEXT NOT NULL,
              incident_id TEXT NOT NULL, parent_job_id TEXT NOT NULL,
              ordinal INTEGER NOT NULL, kind TEXT NOT NULL, value INTEGER,
              rationale TEXT NOT NULL, success_criterion TEXT NOT NULL,
              source_params_json TEXT NOT NULL, state TEXT NOT NULL,
              candidate_job_id TEXT UNIQUE, verification_note TEXT,
              UNIQUE(report_id,ordinal));
            CREATE INDEX IF NOT EXISTS idx_agentic_reports_incident ON agentic_reports(incident_id, created_at);
            """)

    def connect(self):
        db = sqlite3.connect(str(self.path), timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=15000")
        db.execute("PRAGMA journal_mode=WAL")
        return db

    def report(self, report_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM agentic_reports WHERE id=?", (report_id,)).fetchone()
        if not row:
            return None
        data = dict(row)
        data["hypotheses"] = json.loads(data.pop("hypotheses_json"))
        data["tool_trace"] = json.loads(data.pop("trace_json"))
        data["experiments"] = self.experiments(report_id)
        return data

    def experiments(self, report_id):
        with self.connect() as db:
            rows = db.execute("SELECT * FROM agentic_experiments WHERE report_id=? ORDER BY ordinal", (report_id,)).fetchall()
        return [{**dict(row), "source_parameters": json.loads(row["source_params_json"])} for row in rows]

    def experiment(self, experiment_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM agentic_experiments WHERE id=?", (experiment_id,)).fetchone()
        return ({**dict(row), "source_parameters": json.loads(row["source_params_json"])} if row else None)

    def list(self, incident_id, limit=10):
        with self.connect() as db:
            rows = db.execute("SELECT id FROM agentic_reports WHERE incident_id=? ORDER BY created_at DESC LIMIT ?",
                              (incident_id, max(1, min(int(limit), 50)))).fetchall()
        return [self.report(row["id"]) for row in rows]

    def save(self, incident_id, job, model, result, plan):
        report_id = uuid.uuid4().hex[:24]
        disposition = "EXISTING_PLAN_" + plan["state"] if plan else "ADVISORY"
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT INTO agentic_reports VALUES(?,?,?,?,?,?,?,?,?,?)", (
                report_id, incident_id, job["id"], time.time(), model, result["summary"],
                json.dumps(result["hypotheses"]), json.dumps(result["tool_trace"]),
                plan["id"] if plan else None, disposition))
            for i, exp in enumerate(result["experiments"]):
                eligibility = _eligibility(exp, job, plan)
                db.execute("INSERT INTO agentic_experiments VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                    uuid.uuid4().hex[:24], report_id, incident_id, job["id"], i,
                    exp["kind"], exp["value"], exp["rationale"], exp["success_criterion"],
                    json.dumps(job.get("parameters") or {}, sort_keys=True), eligibility, None, None))
            db.commit()
        return self.report(report_id)

    def approve(self, experiment_id, *, store, incidents, remediations, catalog, acknowledge):
        if acknowledge is not True:
            raise AgenticError("Explicit operator acknowledgement required")
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM agentic_experiments WHERE id=?", (experiment_id,)).fetchone()
            if row is None:
                raise AgenticError("Unknown experiment")
            exp = dict(row)
            if exp["candidate_job_id"]:
                db.commit()
                return self.experiment(experiment_id)  # Existing job: idempotent retry.
            if exp["state"] != "AWAITING_OPERATOR":
                raise AgenticError("Experiment not eligible for execution")
            if db.execute("SELECT 1 FROM agentic_experiments WHERE parent_job_id=? AND candidate_job_id IS NOT NULL LIMIT 1",
                          (exp["parent_job_id"],)).fetchone():
                raise AgenticError("A candidate has already been submitted for this failed job")
            if _previous_plan(remediations, exp["incident_id"]) is not None:
                raise AgenticError("A remediation already exists for this incident")
            incident = incidents.get(exp["incident_id"])
            job = store.get(exp["parent_job_id"])
            if not incident or incident["state"] != "open" or not job or job["status"] != "failed":
                raise AgenticError("Original incident is no longer eligible")
            finding = classify(job, time.time())
            if not finding or finding.code != incident["code"]:
                raise AgenticError("Original error no longer supports incident")
            source = json.loads(exp["source_params_json"])
            if (job.get("parameters") != source or job["kind"] != "yolo_val" or
                job.get("dataset_id") not in catalog.get("datasets", {}) or
                job.get("model_id") not in catalog.get("models", {})):
                raise AgenticError("Source parameters or catalog registration changed")
            if set(source) - {"batch", "workers", "imgsz", "device"} or source.get("device") != "0" or source.get("imgsz") not in {320, 640, 960, 1280}:
                raise AgenticError("Unsupported source job configuration")
            suggestion = {"kind": exp["kind"], "value": exp["value"]}
            if _eligibility(suggestion, job, None) != "AWAITING_OPERATOR":
                raise AgenticError("Suggested parameter change is not eligible")
            params = {**source, exp["kind"]: exp["value"]}
            # Worker setting only affects the trial job, never the container config.
            try:
                candidate = store.submit("yolo_val", job["dataset_id"], job["model_id"],
                                         params, max_attempts=2, request_key=f"agentic:{experiment_id}")
            except ValueError as exc:
                raise AgenticError("Failed idempotent candidate submission") from exc
            db.execute("UPDATE agentic_experiments SET candidate_job_id=?,state='SUBMITTED' WHERE id=?",
                       (candidate["id"], experiment_id))
            db.commit()
        return self.experiment(experiment_id)


    def verify(self, experiment_id, *, store, artifact_root):
        """Verify replacement execution and artifact provenance, not causal benefit."""
        experiment = self.experiment(experiment_id)
        if not experiment:
            raise AgenticError("Unknown experiment")
        if not experiment["candidate_job_id"]:
            return experiment
        job = store.get(experiment["candidate_job_id"])
        parent = store.get(experiment["parent_job_id"])
        if job is None:
            state, note = "UNVERIFIED", "Candidate job missing"
        elif job["status"] in {"queued", "running"}:
            state, note = ("RUNNING" if job["status"] == "running" else "SUBMITTED"), "Candidate not complete"
        elif job["status"] == "failed":
            state, note = "FAILED", "Candidate failed; inspect recorded error"
        else:
            result = job.get("result") or {}
            metrics = ["precision", "recall", "map50", "map50_95"]
            good = all(isinstance(result.get(k), (int, float)) and
                       not isinstance(result.get(k), bool) and math.isfinite(result[k]) and
                       0 <= result[k] <= 1 for k in metrics)
            desired = {**experiment["source_parameters"], experiment["kind"]: experiment["value"]}
            provenance = (parent is not None and job["kind"] == "yolo_val" and
                          job["dataset_id"] == parent["dataset_id"] and
                          job["model_id"] == parent["model_id"] and
                          job["parameters"] == desired and
                          result.get("kind") == "yolo_val" and
                          result.get("artifact_attempt") == job["attempts"] and
                          isinstance(result.get("artifact_dir"), str) and
                          result["artifact_dir"].startswith("attempts/") and good and
                          (experiment["kind"] != "workers" or
                           result.get("workers_requested") == experiment["value"]))
            verified = False
            if provenance:
                try:
                    artifact = committed_artifact_dir(job, artifact_root)
                    stored_result = json.loads((artifact / "result.json").read_text(encoding="utf-8"))
                    verified = stored_result == result
                except (OSError, ValueError, TypeError):
                    verified = False
            state = "VERIFIED" if verified else "UNVERIFIED"
            note = ("Candidate completed with valid evaluation metrics and matching committed "
                    "artifact; success does not prove root cause or performance improvement."
                    if verified else "Missing or inconsistent candidate metrics or committed artifacts")
        with self.connect() as db:
            db.execute("UPDATE agentic_experiments SET state=?,verification_note=? WHERE id=?",
                       (state, note, experiment_id))
        return self.experiment(experiment_id)


def investigate_agentic(*, incident_id, incidents, store, remediations, catalog, ledger,
                       model, url, token, infer=None):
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
    if infer is None:
        try:
            result = infer_gpu_agent_bridge(bundle, model=model, url=url, token=token,
                                            path="/v3/investigate")
        except BridgeError as exc:
            raise AgenticError(str(exc)) from exc
    else:
        result = infer(bundle, model=model)
    result = _validate_report(result)
    return ledger.save(incident_id, job, model, result, plan)
