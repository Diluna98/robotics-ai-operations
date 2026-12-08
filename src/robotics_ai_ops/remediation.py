"""Conservative, operator-approved remediation for recorded YOLO CUDA memory failures.

The original job is immutable. A candidate is a distinct, idempotently submitted job.
A separate SQLite ledger records proposals, approvals and verification evidence.
The agent does NOT change workers, containers, model weights or GPU settings.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from pathlib import Path

from .ops_diagnostics import IncidentLedger, classify
from .artifacts import committed_artifact_dir
from .store import Store


SCHEMA = """
CREATE TABLE IF NOT EXISTS remediation_plans (
 id TEXT PRIMARY KEY,
 incident_id TEXT NOT NULL,
 parent_job_id TEXT NOT NULL UNIQUE,
 candidate_job_id TEXT UNIQUE,
 state TEXT NOT NULL CHECK(state IN ('PROPOSED','SUBMITTED','RUNNING','VERIFIED','FAILED','UNVERIFIED')),
 source_parameters_json TEXT NOT NULL,
 candidate_parameters_json TEXT NOT NULL,
 explanation TEXT NOT NULL,
 verification_note TEXT,
 created_at REAL NOT NULL,
 updated_at REAL NOT NULL
);
"""


class RemediationError(ValueError):
    """The available evidence or requested state transition is insufficient."""


class RemediationLedger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript(SCHEMA)

    def connect(self):
        db = sqlite3.connect(str(self.path), timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=15000")
        db.execute("PRAGMA journal_mode=WAL")
        return db

    @staticmethod
    def _decode(row):
        if row is None:
            return None
        result = dict(row)
        result["source_parameters"] = json.loads(result.pop("source_parameters_json"))
        result["candidate_parameters"] = json.loads(result.pop("candidate_parameters_json"))
        return result

    def get(self, plan_id):
        with self.connect() as db:
            return self._decode(db.execute("SELECT * FROM remediation_plans WHERE id=?", (plan_id,)).fetchone())

    def list(self, limit=50):
        with self.connect() as db:
            return [self._decode(row) for row in db.execute(
                "SELECT * FROM remediation_plans ORDER BY created_at DESC LIMIT ?", (max(1, min(int(limit), 100)),))]

    def propose(self, incident_id: str, incident_ledger: IncidentLedger, store: Store, catalog: dict):
        incident = incident_ledger.get(incident_id)
        if not incident:
            raise RemediationError("Incident does not exist")
        supported = {"GPU_MEMORY_EXHAUSTED", "DATALOADER_SHARED_MEMORY_PRESSURE"}
        if incident["state"] != "open" or incident["code"] not in supported:
            raise RemediationError("Only open, supported GPU or DataLoader memory incidents can be remediated")
        parent = store.get(incident["job_id"])
        if parent is None or parent["status"] != "failed" or parent["kind"] != "yolo_val":
            raise RemediationError("Original job must be a terminal failed YOLO validation")
        # A stored incident code is NOT enough to authorize an action.
        # Re-evaluate the current terminal error in the original job.
        finding = classify(parent, time.time())
        if not finding or finding.code != incident["code"]:
            raise RemediationError("Original error no longer supports this incident classification")
        params = dict(parent.get("parameters") or {})
        batch = params.get("batch")
        if isinstance(batch, bool) or not isinstance(batch, int) or batch < 1 or batch > 32:
            raise RemediationError("Original batch must be an integer between 1 and 32")
        if parent.get("dataset_id") not in catalog.get("datasets", {}) or parent.get("model_id") not in catalog.get("models", {}):
            raise RemediationError("Original dataset/model is not in the trusted catalog")
        if params.get("device") != "0":
            raise RemediationError("Only CUDA device 0 jobs can use this remediation")
        allowed_params = {"batch", "imgsz", "device", "workers"}
        if set(params) - allowed_params or not {"batch", "imgsz", "device"}.issubset(params) or params.get("imgsz") not in (320, 640, 960, 1280):
            raise RemediationError("Unsupported original job parameters")
        if "workers" in params and (isinstance(params["workers"], bool) or
                                    not isinstance(params["workers"], int) or
                                    not 0 <= params["workers"] <= 8):
            raise RemediationError("Unsupported DataLoader workers setting")
        if incident["code"] == "GPU_MEMORY_EXHAUSTED":
            if batch < 2:
                raise RemediationError("Cannot halve batch size below one")
            candidate = {**params, "batch": max(1, batch // 2)}
            plan_id = hashlib.sha256(f"oom-batch-v1:{incident['job_id']}".encode()).hexdigest()[:24]
            explanation = (f"Recorded CUDA allocation failure. Propose a separate YOLO validation with batch "
                           f"{batch} reduced to {candidate['batch']}; original job and artifacts remain unchanged.")
        else:
            if params.get("workers") == 0:
                raise RemediationError("Job already used workers=0; this mitigation cannot reduce workers further")
            candidate = {**params, "workers": 0}
            plan_id = hashlib.sha256(f"shm-workers-v1:{incident['job_id']}".encode()).hexdigest()[:24]
            explanation = ("PyTorch DataLoader bus error suggests possible container shared-memory pressure. "
                           "Propose a separate job with workers=0 to remove DataLoader subprocesses. "
                           "This does not alter Docker memory limits; success alone will not prove the root cause. "
                           "Keep the original failed job and artifacts unchanged.")
        now = time.time()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""INSERT OR IGNORE INTO remediation_plans
                (id,incident_id,parent_job_id,candidate_job_id,state,source_parameters_json,
                 candidate_parameters_json,explanation,verification_note,created_at,updated_at)
                VALUES(?,?,?,NULL,'PROPOSED',?,?,?,?,?,?)""",
                (plan_id, incident_id, parent["id"], json.dumps(params, sort_keys=True),
                 json.dumps(candidate, sort_keys=True), explanation, None, now, now))
            db.commit()
        return self.get(plan_id)

    def approve(self, plan_id: str, store: Store, catalog: dict, *, acknowledge: bool):
        if acknowledge is not True:
            raise RemediationError("Explicit operator acknowledgement required")
        plan = self.get(plan_id)
        if not plan:
            raise RemediationError("Unknown remediation plan")
        if plan["candidate_job_id"]:
            return plan  # Repeat approval cannot create a second candidate.
        parent = store.get(plan["parent_job_id"])
        if parent is None or parent["status"] != "failed" or parent["kind"] != "yolo_val":
            raise RemediationError("Original job is no longer an eligible failure")
        params = plan["candidate_parameters"]
        source = plan["source_parameters"]
        candidate_params = plan["candidate_parameters"]
        current_finding = classify(parent, time.time())
        if current_finding is None:
            raise RemediationError("Original error no longer supports remediation")
        if current_finding.code == "GPU_MEMORY_EXHAUSTED":
            expected_candidate = {**source, "batch": max(1, source["batch"] // 2)}
            valid_change = source["batch"] >= 2 and candidate_params == expected_candidate
        elif current_finding.code == "DATALOADER_SHARED_MEMORY_PRESSURE":
            expected_candidate = {**source, "workers": 0}
            valid_change = source.get("workers") != 0 and candidate_params == expected_candidate
        else:
            valid_change = False
        if (parent.get("parameters") != source or
                parent.get("dataset_id") not in catalog.get("datasets", {}) or
                parent.get("model_id") not in catalog.get("models", {}) or
                not valid_change):
            raise RemediationError("Original evidence, approved change or registered assets changed")
        if plan["state"] != "PROPOSED":
            raise RemediationError("Only proposed remediations can be approved")
        # Idempotency prevents duplicate jobs if API crashes after job submission but
        # before the separate remediation ledger is updated, or requests race.
        candidate = store.submit(
            kind="yolo_val", dataset_id=parent["dataset_id"], model_id=parent["model_id"],
            parameters=params, max_attempts=2, request_key=f"remediation:{plan_id}")
        now = time.time()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("""UPDATE remediation_plans
                SET candidate_job_id=?,state='SUBMITTED',updated_at=?
                WHERE id=? AND (candidate_job_id IS NULL OR candidate_job_id=?)""",
                (candidate["id"], now, plan_id, candidate["id"]))
            db.commit()
        return self.get(plan_id)

    def verify(self, plan_id: str, store: Store, artifact_root: Path):
        plan = self.get(plan_id)
        if not plan:
            raise RemediationError("Unknown remediation plan")
        if not plan["candidate_job_id"]:
            return plan
        job = store.get(plan["candidate_job_id"])
        if job is None:
            state, note = "UNVERIFIED", "Candidate job missing from queue"
        elif job["status"] in ("queued", "running"):
            state, note = ("RUNNING" if job["status"] == "running" else "SUBMITTED"), "Candidate not complete"
        elif job["status"] == "failed":
            state, note = "FAILED", "Candidate failed; inspect the candidate job error and event history"
        else:
            parent = store.get(plan["parent_job_id"])
            result = job.get("result") or {}
            metrics = ["precision", "recall", "map50", "map50_95"]
            good_metrics = all(isinstance(result.get(k), (int, float)) and
                               not isinstance(result.get(k), bool) and math.isfinite(result[k]) and
                               0 <= result[k] <= 1 for k in metrics)
            expected = (parent is not None and job["kind"] == "yolo_val" and
                        job["dataset_id"] == parent["dataset_id"] and
                        job["model_id"] == parent["model_id"] and
                        job["parameters"] == plan["candidate_parameters"] and
                        result.get("artifact_attempt") == job["attempts"] and
                        isinstance(result.get("artifact_dir"), str) and
                        result.get("artifact_dir", "").startswith("attempts/") and
                        result.get("kind") == "yolo_val" and good_metrics and
                        ("workers" not in plan["candidate_parameters"] or
                         result.get("workers_requested") == plan["candidate_parameters"]["workers"]))
            artifact_verified = False
            if expected:
                try:
                    artifact = committed_artifact_dir(job, artifact_root)
                    stored_result = json.loads((artifact / "result.json").read_text(encoding="utf-8"))
                    artifact_verified = stored_result == result
                except (OSError, ValueError, json.JSONDecodeError):
                    artifact_verified = False
            if expected and artifact_verified:
                state, note = "VERIFIED", ("Candidate succeeded with valid mAP/precision/recall, "
                    "a committed attempt pointer and matching result.json. This verifies recovery execution, "
                    "not accuracy equivalence or performance improvement against a successful baseline.")
            else:
                state, note = "UNVERIFIED", ("Candidate succeeded but metrics, committed artifact provenance "
                    "or stored result consistency could not be verified")
        if plan["state"] != state or plan["verification_note"] != note:
            with self.connect() as db:
                db.execute("""UPDATE remediation_plans SET state=?,verification_note=?,updated_at=? WHERE id=?""",
                           (state, note, time.time(), plan_id))
        return self.get(plan_id)
