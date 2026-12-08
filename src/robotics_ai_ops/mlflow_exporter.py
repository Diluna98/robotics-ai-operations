"""Eventually consistent MLflow export of durable completed Robotics AI Ops jobs.

This exporter does not run inference or modify job outcomes. It is intentionally
independent of the worker, so a tracking-server outage cannot fail a GPU job.
Run one exporter instance per SQLite database; duplicate exporters are unsupported.
"""
from __future__ import annotations

import argparse
import logging
import math
import os
import sqlite3
import time
from pathlib import Path

from .settings import Settings
from .store import Store
from .artifacts import committed_artifact_dir

LOG = logging.getLogger("robotics_ai_ops.mlflow_exporter")

SYNC_SCHEMA = """
CREATE TABLE IF NOT EXISTS mlflow_exports (
    job_id TEXT PRIMARY KEY,
    mlflow_run_id TEXT,
    state TEXT NOT NULL DEFAULT 'pending',
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt_at REAL NOT NULL DEFAULT 0,
    last_error TEXT,
    updated_at REAL NOT NULL,
    FOREIGN KEY(job_id) REFERENCES jobs(id)
);
"""

MEASUREMENTS = {
    "precision", "recall", "map50", "map50_95", "duration_s", "job_duration_s",
    "validation_images", "annotated_images", "background_images", "valid_boxes",
    "invalid_label_lines",
}
TELEMETRY_MEASUREMENTS = {
    "samples", "gpu_util_mean_percent", "gpu_memory_peak_mib"
}


def init_export_table(store: Store) -> None:
    with store.connect() as db:
        db.executescript(SYNC_SCHEMA)


def pending_job_ids(store: Store, *, limit: int = 50, now: float | None = None) -> list[str]:
    now = time.time() if now is None else now
    with store.connect() as db:
        return [r["id"] for r in db.execute("""
            SELECT j.id FROM jobs j
            LEFT JOIN mlflow_exports e ON j.id = e.job_id
            WHERE j.status IN ('succeeded','failed')
              AND (e.job_id IS NULL OR (e.state != 'synced' AND e.next_attempt_at <= ?))
            ORDER BY j.completed_at, j.id LIMIT ?
        """, (now, limit)).fetchall()]


def get_record(store: Store, job_id: str) -> dict | None:
    with store.connect() as db:
        row = db.execute("SELECT * FROM mlflow_exports WHERE job_id=?", (job_id,)).fetchone()
    return dict(row) if row else None


def save_record(store: Store, job_id: str, *, run_id: str | None, state: str,
                error: str | None = None, attempts: int = 0, next_attempt: float = 0) -> None:
    with store.connect() as db:
        db.execute("""
            INSERT INTO mlflow_exports(job_id, mlflow_run_id, state, attempts,
                                       next_attempt_at, last_error, updated_at)
            VALUES(?,?,?,?,?,?,?)
            ON CONFLICT(job_id) DO UPDATE SET
                mlflow_run_id=excluded.mlflow_run_id,
                state=excluded.state,
                attempts=excluded.attempts,
                next_attempt_at=excluded.next_attempt_at,
                last_error=excluded.last_error,
                updated_at=excluded.updated_at
        """, (job_id, run_id, state, attempts, next_attempt, error, time.time()))


def numeric_metrics(job: dict) -> dict[str, float]:
    result = job.get("result") or {}
    metrics = {}
    for key in MEASUREMENTS:
        val = result.get(key)
        if isinstance(val, (float, int)) and not isinstance(val, bool) and math.isfinite(float(val)):
            metrics[key] = float(val)
    telemetry = result.get("telemetry") or {}
    for key in TELEMETRY_MEASUREMENTS:
        val = telemetry.get(key)
        if isinstance(val, (float, int)) and not isinstance(val, bool) and math.isfinite(float(val)):
            metrics[key] = float(val)
    metrics["attempts"] = float(job["attempts"])
    return metrics


def _get_experiment(client, name: str) -> str:
    exp = client.get_experiment_by_name(name)
    return str(exp.experiment_id if exp else client.create_experiment(name))


def _find_existing_run(client, experiment_id: str, job_id: str) -> str | None:
    # The job ID is constrained to UUID hex by Store.submit, safe in this filter.
    found = client.search_runs([experiment_id],
                               filter_string=f"tags.robotops_job_id = '{job_id}'",
                               max_results=1)
    return str(found[0].info.run_id) if found else None


def sync_one(store: Store, artifact_root: Path, client, experiment_name: str, job_id: str) -> str:
    job = store.get(job_id)
    if not job or job["status"] not in ("succeeded", "failed"):
        raise ValueError("Only completed jobs can be exported")
    prior = get_record(store, job_id) or {}
    run_id = prior.get("mlflow_run_id")
    attempts = int(prior.get("attempts") or 0)
    try:
        exp_id = _get_experiment(client, experiment_name)
        if not run_id:
            run_id = _find_existing_run(client, exp_id, job_id)
        if not run_id:
            created = client.create_run(exp_id, tags={
                "robotops_job_id": job_id,
                "mlflow.runName": f"{job['kind']} {job_id[:8]}",
            })
            run_id = str(created.info.run_id)
        # Save run ID before any uploads. Retries reuse it rather than creating a new run.
        save_record(store, job_id, run_id=run_id, state="pending", attempts=attempts)
        client.set_tag(run_id, "robotops_job_id", job_id)
        client.set_tag(run_id, "robotops_status", job["status"])
        if job.get("error"):
            client.set_tag(run_id, "robotops_error", str(job["error"])[:450])
        for key in ("kind", "dataset_id", "model_id"):
            if job.get(key) is not None:
                client.log_param(run_id, key, str(job[key]))
        for key, value in (job.get("parameters") or {}).items():
            if isinstance(value, (str, int, float, bool)):
                client.log_param(run_id, f"request_{key}", str(value))
        for key, value in numeric_metrics(job).items():
            client.log_metric(run_id, key, value)
        job_dir = committed_artifact_dir(job, artifact_root)
        for name in ("result.json", "gpu_telemetry.csv"):
            path = job_dir / name
            if path.is_file():
                client.log_artifact(run_id, str(path), artifact_path="robotops")
        client.set_terminated(run_id, status="FINISHED" if job["status"] == "succeeded" else "FAILED")
        save_record(store, job_id, run_id=run_id, state="synced", attempts=attempts + 1)
        LOG.info("exported job=%s mlflow_run=%s", job_id, run_id)
        return run_id
    except Exception as exc:
        attempts += 1
        delay_s = min(300, 2 ** min(attempts, 8))
        save_record(store, job_id, run_id=run_id, state="pending", attempts=attempts,
                    next_attempt=time.time() + delay_s, error=f"{type(exc).__name__}: {exc}"[:450])
        LOG.warning("export failed job=%s retry_in=%ss: %s", job_id, delay_s, exc)
        raise


def sync_available(store: Store, artifact_root: Path, client, experiment_name: str,
                   limit: int = 50) -> tuple[int, int]:
    exported = failed = 0
    for job_id in pending_job_ids(store, limit=limit):
        try:
            sync_one(store, artifact_root, client, experiment_name, job_id)
            exported += 1
        except Exception:
            failed += 1
    return exported, failed


def main(argv=None):
    p = argparse.ArgumentParser(description="Export completed Robotics AI Ops jobs to MLflow")
    p.add_argument("--once", action="store_true", help="Export pending jobs and exit")
    p.add_argument("--db", type=Path, help="Jobs SQLite file; defaults to ROBOTOPS_DB")
    p.add_argument("--artifacts", type=Path, help="Result artifacts directory")
    p.add_argument("--uri", help="MLflow server URI; defaults to MLFLOW_TRACKING_URI")
    p.add_argument("--experiment", default=os.environ.get("ROBOTOPS_MLFLOW_EXPERIMENT", "robotics-ai-ops"))
    p.add_argument("--poll", type=float, default=5.0)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = Settings.from_env()
    uri = args.uri or os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        p.error("Set MLFLOW_TRACKING_URI or pass --uri")
    # Optional dependency is imported only for this process.
    try:
        from mlflow.tracking import MlflowClient
    except ImportError as exc:
        p.error("MLflow SDK missing; install with: python -m pip install 'mlflow==3.7.0'")
    store = Store(args.db or settings.db_path)
    init_export_table(store)
    client = MlflowClient(tracking_uri=uri)
    root = args.artifacts or settings.artifact_root
    while True:
        exported, failed = sync_available(store, root, client, args.experiment)
        print(f"MLflow export: {exported} synced, {failed} failed, server={uri}", flush=True)
        if args.once:
            if failed:
                raise SystemExit(1)
            return
        time.sleep(max(1, args.poll))


if __name__ == "__main__":
    main()
