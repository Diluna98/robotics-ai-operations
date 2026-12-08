"""Conservative, read-only job diagnostics with a durable incident ledger.

The supervisor NEVER executes remediation or updates the jobs database.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Finding:
    job_id: str
    code: str
    severity: str
    explanation: str
    action: str
    status: str
    attempts: int
    evidence: str
    active: bool = True


def _short_evidence(error: str | None) -> str:
    if not error:
        return ""
    # Never include unbounded error logs or apparent secrets in incident records.
    s = str(error).replace("\r", " ").replace("\n", " ")[:500]
    s = re.sub(r"(?i)(api[_-]?key|token|password|secret)\s*[:=]\s*\S+", r"\1=[REDACTED]", s)
    s = re.sub(r"(?i)bearer\s+\S+", "Bearer [REDACTED]", s)
    return s[:240]


def classify(job: dict, now: float, queue_limit_s=300.0, lease_grace_s=10.0) -> Finding | None:
    """Use explicit evidence only. These categories are hypotheses, not root cause proofs."""
    status = str(job.get("status") or "")
    attempts = int(job.get("attempts") or 0)
    jid = str(job["id"])
    err = str(job.get("error") or "")
    text = err.lower()
    evidence = _short_evidence(err)
    kwargs = dict(job_id=jid, status=status, attempts=attempts, evidence=evidence)
    if status == "failed":
        # A PyTorch DataLoader bus error is a SHARED MEMORY hypothesis, not a
        # CUDA allocation failure. Require an explicit DataLoader/worker signal
        # to avoid classifying unrelated bus errors as shared-memory incidents.
        if (("dataloader worker" in text and "bus error" in text) or
                ("unexpected bus error encountered in worker" in text and "shared memory" in text)):
            return Finding(code="DATALOADER_SHARED_MEMORY_PRESSURE", severity="warning",
                explanation="A DataLoader worker crashed with a bus error. Shared-memory pressure is a likely explanation, but not a verified root cause.",
                action="Inspect the container /dev/shm limit and DataLoader settings. For a registered YOLO job, propose an operator-approved replacement with workers=0; verify under comparable conditions. Do not treat this as CUDA VRAM exhaustion.", **kwargs)
        if re.search(r"(cuda\s+out\s+of\s+memory|outofmemoryerror|cudnn_status_alloc_failed|gpu\s+out\s+of\s+memory)", text):
            return Finding(code="GPU_MEMORY_EXHAUSTED", severity="critical",
                explanation="GPU allocation failed; the workload may exceed available device memory.",
                action="Review peak memory and model placement. Test a reduced batch size in a new controlled job after operator approval. Do not retry unchanged automatically.", **kwargs)
        if any(s in text for s in ("no cuda gpus are available", "torch not compiled with cuda", "cuda unavailable", "cuda driver version is insufficient", "no nvidia driver")):
            return Finding(code="GPU_RUNTIME_UNAVAILABLE", severity="critical",
                explanation="The recorded error indicates CUDA or GPU runtime was unavailable.",
                action="Check container GPU reservation, driver visibility, and PyTorch CUDA support; do not modify the running deployment automatically.", **kwargs)
        if any(s in text for s in ("modulenotfounderror", "importerror:", "no module named")):
            return Finding(code="DEPENDENCY_FAILURE", severity="warning",
                explanation="A Python dependency could not be imported.",
                action="Inspect the pinned container image and dependency lock; rebuild and test a candidate image before deployment.", **kwargs)
        if any(s in text for s in ("dataset not found", "filenotfounderror", "invalid annotation", "cannot find dataset", "dataset yaml")):
            return Finding(code="DATASET_FAILURE", severity="warning",
                explanation="The workload reported a missing or invalid dataset resource.",
                action="Check the trusted dataset catalog, mounted paths, labels, and dataset version before submitting a corrected job.", **kwargs)
        if "worker lease expired after maximum attempts" in text:
            return Finding(code="LEASE_RETRIES_EXHAUSTED", severity="critical",
                explanation="A worker repeatedly lost ownership until all attempts were exhausted.",
                action="Inspect worker restarts, heartbeat logs and GPU process termination; do not increase retry count until the cause is understood.", **kwargs)
        return Finding(code="UNCLASSIFIED_FAILURE", severity="warning",
            explanation="A job failed, but its recorded error does not support a specific diagnosis.",
            action="Inspect the job event history and the worker logs; record verified root cause before remediation.", **kwargs)
    if status == "running":
        lease = job.get("lease_until")
        if lease is None or float(lease) < now - lease_grace_s:
            return Finding(code="EXPIRED_WORKER_LEASE", severity="warning",
                explanation="The job has no valid recorded worker lease.",
                action="Check whether the worker is alive and whether another worker has reclaimed this job. Avoid manual duplicate execution.", **kwargs)
    if status == "queued" and now - float(job.get("created_at") or now) > queue_limit_s:
        return Finding(code="QUEUE_WAIT_EXCEEDED", severity="warning",
            explanation="The job has waited longer than the configured queue threshold.",
            action="Check worker availability and queue capacity. Review admission control before changing scheduling or capacity.", **kwargs)
    if status == "succeeded" and attempts > 1:
        return Finding(code="RECOVERED_AFTER_RETRY", severity="info", active=False,
            explanation="The job completed after one or more failed or interrupted attempts.",
            action="Review prior attempts and retained private artifacts as a reliability audit; no remediation is required solely by this finding.", **kwargs)
    return None


SCHEMA = """
CREATE TABLE IF NOT EXISTS incidents (
 id TEXT PRIMARY KEY,
 job_id TEXT NOT NULL,
 code TEXT NOT NULL,
 severity TEXT NOT NULL,
 state TEXT NOT NULL CHECK(state IN ('open','resolved')),
 first_seen REAL NOT NULL,
 last_seen REAL NOT NULL,
 resolved_at REAL,
 explanation TEXT NOT NULL,
 action TEXT NOT NULL,
 evidence TEXT NOT NULL,
 attempts INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_incidents_state ON incidents(state,last_seen);
"""


class IncidentLedger:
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

    def reconcile(self, findings: list[Finding], observed_job_ids: set[str], now: float):
        """Idempotent scan. Only resolve incidents for jobs seen in this scan."""
        seen = set()
        with self.connect() as db:
            for f in findings:
                iid = hashlib.sha256(f"{f.job_id}:{f.code}".encode()).hexdigest()[:24]
                seen.add((f.job_id, f.code))
                state = "open" if f.active else "resolved"
                row = db.execute("SELECT state FROM incidents WHERE id=?", (iid,)).fetchone()
                if row is None:
                    db.execute("""INSERT INTO incidents VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                               (iid, f.job_id, f.code, f.severity, state, now, now,
                                None if f.active else now, f.explanation, f.action, f.evidence, f.attempts))
                else:
                    resolved_at = None if f.active else now
                    if row["state"] == "resolved" and state == "resolved":
                        # Preserve the original resolution timestamp for stable history.
                        db.execute("""UPDATE incidents SET last_seen=?, explanation=?,action=?,evidence=?,attempts=? WHERE id=?""",
                                   (now, f.explanation, f.action, f.evidence, f.attempts, iid))
                    else:
                        db.execute("""UPDATE incidents SET state=?,severity=?,last_seen=?,resolved_at=?,
                                   explanation=?,action=?,evidence=?,attempts=? WHERE id=?""",
                                   (state, f.severity, now, resolved_at, f.explanation, f.action, f.evidence, f.attempts, iid))
            for jid in observed_job_ids:
                for row in db.execute("SELECT id,code FROM incidents WHERE job_id=? AND state='open'", (jid,)).fetchall():
                    if (jid, row["code"]) not in seen:
                        db.execute("UPDATE incidents SET state='resolved',resolved_at=?,last_seen=? WHERE id=?",
                                   (now, now, row["id"]))
            db.commit()

    def list(self, limit=100, state=None):
        if not (1 <= limit <= 1000):
            raise ValueError("Invalid limit")
        if state not in (None, "open", "resolved"):
            raise ValueError("Invalid state")
        with self.connect() as db:
            if state:
                rows = db.execute("SELECT * FROM incidents WHERE state=? ORDER BY last_seen DESC LIMIT ?", (state, limit)).fetchall()
            else:
                rows = db.execute("SELECT * FROM incidents ORDER BY last_seen DESC LIMIT ?", (limit,)).fetchall()
            return [dict(row) for row in rows]

    def get(self, incident_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM incidents WHERE id=?", (incident_id,)).fetchone()
            return dict(row) if row else None


def scan_jobs(job_db: Path, incident_db: Path, *, now=None, queue_limit_s=300.0, limit=10000):
    """Read job states without acquiring, completing or resubmitting any job."""
    path = Path(job_db)
    if not path.is_file():
        raise FileNotFoundError(f"Job database does not exist: {path}")
    now = time.time() if now is None else float(now)
    if not (1 <= limit <= 100000):
        raise ValueError("Invalid scan limit")
    # Never create or modify the source job database.
    with sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True) as db:
        db.row_factory = sqlite3.Row
        total = db.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
        rows = [dict(x) for x in db.execute("SELECT id,status,error,attempts,lease_until,created_at FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()]
    findings = [f for row in rows if (f := classify(row, now, queue_limit_s=queue_limit_s))]
    ledger = IncidentLedger(incident_db)
    ledger.reconcile(findings, {row["id"] for row in rows}, now)
    return {"jobs_scanned": len(rows), "jobs_total": total, "partial_scan": total > len(rows),
            "findings": len(findings), "open_incidents": len(ledger.list(limit=1000, state="open")),
            "diagnostics_only": True}
