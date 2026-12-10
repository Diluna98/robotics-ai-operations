"""Constrained single-node Slurm launcher for an isolated CPU audit job.

Uses one existing queued job in the shared SQLite queue. The regular worker
must be stopped so that Slurm is the only worker executing the selected job.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import time
from .settings import Settings
from .store import Store

SLURM_ID = re.compile(r"^[0-9]+(?:;[a-zA-Z0-9_.]+)?$")


def submit(job_id: str, *, store: Store, executor=subprocess.run):
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise ValueError("Invalid job ID")
    with store.connect() as db:
        active = [dict(x) for x in db.execute(
            "SELECT id,kind,status FROM jobs WHERE status IN ('queued','running')").fetchall()]
    if len(active) != 1 or active[0]["id"] != job_id or active[0]["kind"] != "dataset_audit" or active[0]["status"] != "queued":
        raise ValueError("Slurm demo requires exactly one queued dataset_audit job and no running jobs (inspect full queue)")
    cmd = ["sbatch", "--parsable", "--partition=local", "--nodes=1", "--ntasks=1", "--cpus-per-task=1", "--time=00:03:00",
           "--job-name=robotops-audit", "--output=/tmp/robotops-slurm-%j.out", "--wrap=robotops-worker --once"]
    proc = executor(cmd, capture_output=True, text=True, timeout=20, check=True)
    slurm_id = proc.stdout.strip()
    if not SLURM_ID.fullmatch(slurm_id):
        raise RuntimeError("Unexpected Slurm submission response")
    return {"slurm_job_id": slurm_id, "queued_robotops_job_id": job_id, "note": "Slurm job launches a one-shot worker; job claim remains governed by SQLite"}


def main(argv=None):
    p=argparse.ArgumentParser(description="Submit one registered CPU audit job to local Slurm")
    p.add_argument("--job-id", required=True)
    args=p.parse_args(argv)
    store=Store(Settings.from_env().db_path)
    import json
    print(json.dumps(submit(args.job_id,store=store),indent=2))

if __name__ == "__main__":
    main()
