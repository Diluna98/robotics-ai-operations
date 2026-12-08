"""SQLite backed job queue with claim transactions and renewable leases.

Designed for one host and one local SQLite file shared by API and workers.
Not a distributed queue replacement. Every transition is committed to disk.
"""
import json
import hashlib
import sqlite3
import time
import uuid
from pathlib import Path


SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
 id TEXT PRIMARY KEY,
 dedupe_key TEXT UNIQUE,
 request_fingerprint TEXT,
 kind TEXT NOT NULL,
 dataset_id TEXT NOT NULL,
 model_id TEXT,
 parameters_json TEXT NOT NULL,
 status TEXT NOT NULL CHECK(status IN ('queued','running','succeeded','failed')),
 attempts INTEGER NOT NULL DEFAULT 0,
 max_attempts INTEGER NOT NULL DEFAULT 2,
 worker_id TEXT,
 lease_until REAL,
 created_at REAL NOT NULL,
 updated_at REAL NOT NULL,
 started_at REAL,
 completed_at REAL,
 result_json TEXT,
 error TEXT
);
CREATE INDEX IF NOT EXISTS idx_jobs_pick ON jobs(status, created_at);
CREATE TABLE IF NOT EXISTS job_events (
 id INTEGER PRIMARY KEY AUTOINCREMENT,
 job_id TEXT NOT NULL,
 occurred_at REAL NOT NULL,
 event TEXT NOT NULL,
 details TEXT NOT NULL,
 FOREIGN KEY(job_id) REFERENCES jobs(id)
);
CREATE INDEX IF NOT EXISTS idx_events_job ON job_events(job_id,id);
"""


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript(SCHEMA)

    def connect(self):
        db = sqlite3.connect(str(self.path), timeout=15, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA busy_timeout=15000")
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("PRAGMA foreign_keys=ON")
        return db

    @staticmethod
    def as_job(row):
        if row is None:
            return None
        item = dict(row)
        item["parameters"] = json.loads(item.pop("parameters_json"))
        raw_result = item.pop("result_json")
        item["result"] = json.loads(raw_result) if raw_result else None
        return item

    def event(self, db, job_id, name, details=""):
        db.execute("INSERT INTO job_events(job_id,occurred_at,event,details) VALUES(?,?,?,?)",
                   (job_id, time.time(), name, str(details)[:500]))

    def submit(self, kind, dataset_id, model_id=None, parameters=None, max_attempts=2, request_key=None):
        job_id = uuid.uuid4().hex
        now = time.time()
        payload = json.dumps({"kind":kind,"dataset_id":dataset_id,"model_id":model_id,
                              "parameters":parameters or {},"max_attempts":max_attempts}, sort_keys=True)
        fingerprint = hashlib.sha256(payload.encode()).hexdigest()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = (db.execute("SELECT id,request_fingerprint FROM jobs WHERE dedupe_key=?",
                                   (request_key,)).fetchone() if request_key else None)
            if previous:
                db.commit()
                if previous["request_fingerprint"] != fingerprint:
                    raise ValueError("Idempotency key was already used with a different request")
                return self.get(previous["id"])
            db.execute("""INSERT INTO jobs(id,dedupe_key,request_fingerprint,kind,dataset_id,model_id,
                parameters_json,status,max_attempts,created_at,updated_at)
                VALUES(?,?,?,?,?,?,?,'queued',?,?,?)""",
                       (job_id, request_key, fingerprint, kind, dataset_id, model_id,
                        json.dumps(parameters or {}), max_attempts, now, now))
            self.event(db, job_id, "submitted")
            db.commit()
        return self.get(job_id)

    def get(self, job_id):
        with self.connect() as db:
            return self.as_job(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def list(self, limit=50):
        with self.connect() as db:
            return [self.as_job(r) for r in db.execute(
                "SELECT * FROM jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()]

    def events(self, job_id):
        with self.connect() as db:
            return [dict(r) for r in db.execute(
                "SELECT occurred_at,event,details FROM job_events WHERE job_id=? ORDER BY id", (job_id,)).fetchall()]

    def acquire(self, worker_id: str, lease_s: float, now=None):
        now = time.time() if now is None else now
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            # Stop jobs whose worker died after exhausting all claim attempts.
            expired = db.execute("""SELECT id FROM jobs WHERE status='running'
                AND lease_until<? AND attempts>=max_attempts""", (now,)).fetchall()
            for item in expired:
                db.execute("""UPDATE jobs SET status='failed', completed_at=?, updated_at=?,
                    worker_id=NULL, lease_until=NULL,error=? WHERE id=?""",
                           (now, now, "Worker lease expired after maximum attempts", item["id"]))
                self.event(db, item["id"], "failed", "lease exhausted")
            candidate = db.execute("""SELECT * FROM jobs WHERE
                (status='queued' OR (status='running' AND lease_until<?))
                AND attempts<max_attempts ORDER BY created_at,id LIMIT 1""", (now,)).fetchone()
            if candidate is None:
                db.commit()
                return None
            db.execute("""UPDATE jobs SET status='running', worker_id=?, lease_until=?,
                attempts=attempts+1, started_at=COALESCE(started_at,?), updated_at=?, error=NULL
                WHERE id=?""", (worker_id, now+lease_s, now, now, candidate["id"]))
            self.event(db, candidate["id"], "claimed", f"worker={worker_id} attempt={candidate['attempts']+1}")
            db.commit()
            return self.get(candidate["id"])

    def heartbeat(self, job_id, worker_id, lease_s, *, attempt: int):
        with self.connect() as db:
            now = time.time()
            cursor = db.execute("""UPDATE jobs SET lease_until=?,updated_at=?
                 WHERE id=? AND worker_id=? AND status='running'
                 AND lease_until>? AND attempts=?""",
                 (now+lease_s, now, job_id, worker_id, now, attempt))
            return cursor.rowcount == 1

    def complete(self, job_id, worker_id, result, *, attempt: int):
        now = time.time()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            cursor = db.execute("""UPDATE jobs SET status='succeeded',result_json=?,
                updated_at=?,completed_at=?,lease_until=NULL,worker_id=NULL
                WHERE id=? AND status='running' AND worker_id=?
                AND lease_until>? AND attempts=?""",
                (json.dumps(result, allow_nan=False), now, now, job_id, worker_id,
                 now, attempt))
            if cursor.rowcount != 1:
                db.rollback()
                raise RuntimeError("Job lease is no longer owned by worker")
            self.event(db, job_id, "completed", f"attempt={attempt} artifacts={result.get('artifact_dir', 'legacy')}")
            db.commit()

    def fail(self, job_id, worker_id, error, retryable=False, *, attempt: int):
        now = time.time()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""SELECT * FROM jobs WHERE id=? AND worker_id=?
                AND status='running' AND lease_until>?
                AND attempts=?""",
                (job_id, worker_id, now, attempt)).fetchone()
            if row is None:
                db.rollback()
                raise RuntimeError("Job lease is no longer owned by worker")
            retry = retryable and row["attempts"] < row["max_attempts"]
            db.execute("""UPDATE jobs SET status=?,error=?,worker_id=NULL,lease_until=NULL,
                updated_at=?,completed_at=? WHERE id=?""",
                ("queued" if retry else "failed", str(error)[:1000], now,
                 None if retry else now, job_id))
            self.event(db, job_id, "retry_queued" if retry else "failed", str(error)[:200])
            db.commit()

    def counts(self):
        with self.connect() as db:
            counts = {status:0 for status in ("queued", "running", "succeeded", "failed")}
            for r in db.execute("SELECT status,COUNT(*) n FROM jobs GROUP BY status"):
                counts[r["status"]] = r["n"]
            return counts
