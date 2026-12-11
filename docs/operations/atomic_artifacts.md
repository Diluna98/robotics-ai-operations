> **Historical implementation note:** This document records an incremental development stage. Instructions to extract patch archives and statements about earlier untested features may be outdated. For the integrated repository, use [README.md](README.md) and [the current deployment runbook](docs/INTEGRATION.md).

# Durable artifact publication and GPU crash recovery

This update is for the existing `robotics_ai_ops_v1` project that already has the Docker Compose GPU worker and MLflow tracker. It is an incremental change, not a new deployment. It changes no SQLite table schema and does not delete old artifacts or Docker volumes.

## Why this change is needed

Previously all executions of a job wrote to the same `artifacts/<job id>/` directory. When the first worker was interrupted after creating some files, a replacement worker could see or overwrite files from the previous execution. The database guarded job completion using worker ID, but the filesystem outputs were not isolated.

This update makes each claim of a job write into its **own private attempt directory**, for example:

```
artifacts/<job-id>/
  attempts/
    attempt-0001-<random-token>/
      yolo_val/...
      gpu_telemetry.csv
    attempt-0002-<random-token>/
      yolo_val/...
      gpu_telemetry.csv
      result.json
  result.json           # optional, nonauthoritative copy after successful commit
  gpu_telemetry.csv     # optional, nonauthoritative copy after successful commit
```

Only the `artifact_dir` reference in the result of a **succeeded** database row indicates a published attempt. The pointer and job success are written in one SQLite transaction. The attempt number, worker ID, running state and still valid lease are all checked inside that transaction. Heartbeats and failures also check the attempt number. An outdated attempt cannot finalize a result even if the operating system reuses a worker ID.

Output `result.json` is written through a temporary file followed by an atomic filesystem replacement. The existing top level `result.json` and `gpu_telemetry.csv` copies are retained for older local tooling, but they are **not authoritative**. MLflow now reads only the committed attempt directory, with a compatibility fallback for jobs completed before this upgrade.

An interrupted attempt can leave files on disk for debugging; no automatic deletion is performed. They are never exposed by the API result endpoint or by the updated MLflow exporter as successful artifacts. This provides atomic visibility through the database, not an impossible cross filesystem and SQLite transaction guarantee. It also does not provide exactly once execution.

## Install on the existing Windows project

Do not start this procedure while another researcher is using the queue. Ensure no job is `queued` or `running`, and make sure the worker images currently in use are backed up or can be rebuilt.

1. Save `robotops_atomic_artifacts_v1.zip` into `C:\home\robotics_ai_ops_v1` and extract:

   ```powershell
   cd C:\home\robotics_ai_ops_v1
   Expand-Archive .\robotops_atomic_artifacts_v1.zip -DestinationPath . -Force
   python -m pytest -q
   ```

2. Confirm the system is idle, then stop only the GPU worker and tracker:

   ```powershell
   python -m robotics_ai_ops.client list
   $compose = @('-f', 'compose.integration.yaml', '-f', 'compose.gpu.yaml')
   docker compose @compose stop worker tracker
   ```

3. Before replacing the images, create a database backup using SQLite's online backup API. The command keeps a copy in the existing state volume:

   ```powershell
   docker compose @compose exec -T api python -c "import sqlite3; source=sqlite3.connect('/workspace/state/jobs.sqlite3'); target=sqlite3.connect('/workspace/state/jobs_pre_atomic_backup.sqlite3'); source.backup(target); target.close(); source.close(); print('Backup complete')"
   ```

   For an off volume backup, copy the file from the API container to your own backup directory using `docker cp`. This is recommended before shared deployment changes.

4. Rebuild only the services whose source code changed and restart them. The API, MLflow server and persistent volumes are unchanged:

   ```powershell
   docker compose @compose build worker tracker
   docker compose @compose up -d --no-deps --force-recreate worker tracker
   docker compose @compose ps
   ```

5. Submit a new validation job after the updated containers are running:

   ```powershell
   $env:ROBOTOPS_API_KEY = ((Get-Content .env | Where-Object { $_ -like 'ROBOTOPS_API_KEY=*' }) -split '=', 2)[1]
   python -m robotics_ai_ops.client submit --dataset coco128 --kind yolo_val --model yolo11n --device 0
   ```

   Use the **actual returned job ID** to request status. On success, the job's `result` must contain `artifact_attempt: 1` and a relative `artifact_dir` starting with `attempts/`. The corresponding MLflow run should contain `result.json` and `gpu_telemetry.csv` from the committed attempt.

## Optional controlled crash after actual GPU evaluation

After the ordinary GPU job above succeeds, run this ONLY on the isolated local development deployment with no other queued or running jobs:

```powershell
.\scripts\post_eval_crash_probe.ps1
```

This script stops the regular worker, submits a new COCO128 GPU job, then launches a one off worker with an explicitly targeted job ID. That worker performs the **real** YOLO evaluation, writes outputs into the first attempt directory, and deliberately exits after the evaluator returns but before the success transaction. The script confirms that the job remains running with no published result, restores the normal worker, and checks for successful recovery and publication from attempt 2.

Expected final job status: `succeeded`, `attempts: 2`, `result.artifact_attempt: 2`. The first attempt's output remains isolated on disk and must not be used by MLflow as a successful result. Because the first attempt already completed model evaluation before interruption, this test covers a particularly dangerous result publication boundary. It does not interrupt a kernel mid execution.

If the probe fails, its `finally` clause attempts to restart the regular worker. Check `docker compose @compose ps` afterward. The script does not delete volumes or existing jobs.

## Operational boundaries and rollback

* The SQLite job queue is still a single host prototype and not a general distributed queue.
* `Store.complete`, `Store.heartbeat`, and `Store.fail` now require a keyword `attempt` number. Update custom integration code to supply the attempt count returned by `acquire`.
* Old completed jobs remain readable and exportable because MLflow supports their earlier artifact layout.
* Failed and abandoned attempt directories accumulate. Add a retention policy later, but do not delete any directory associated with a running or unexported job.
* The model weights and dataset directories must remain trusted and operator controlled.
* Atomic publication is defined by the database's successful job state plus artifact reference. It is not a globally atomic filesystem/database transaction.
* Exactly once side effects, arbitrary worker disk corruption, cross node recovery and tracking server consistency under multiple concurrent exporters are out of scope.

To roll back application images, first stop the worker and tracker, restore the previous source files and rebuild both images. Do not mix the old exporter with jobs using the new `artifact_dir` pointer: the old exporter will read the optional legacy copies and cannot reliably discover the committed attempt if that copy is missing. Do not delete the data volumes. Reconfirm a completed job and a tracker run after rollback.

