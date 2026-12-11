> **Historical implementation note:** This document records an incremental development stage. Instructions to extract patch archives and statements about earlier untested features may be outdated. For the integrated repository, use [README.md](README.md) and [the current deployment runbook](docs/INTEGRATION.md).

# Inference interruption test, isolated GPU evaluation recovery

This is a **laboratory fault injection test only**. It is an additive change to the existing `robotics_ai_ops_v1` deployment that already passed the atomic artifact recovery test. It adds a special one shot worker entry point and does not change the ordinary worker or database.

## Why

The previous recovery test interrupted the worker **after** it had finished YOLO validation but **before** it committed the result. This test injects a crash while a real evaluation is in progress, after the third completed validation batch. It then verifies that an authorized replacement worker executes the job from scratch and publishes only its own attempt artifacts.

Ultralytics supports `on_val_batch_end` callbacks. The test only entry point registers this callback and invokes a deliberate process termination (`os._exit(83)`) after writing a marker into the **private, uncommitted** attempt directory. The regular worker does not import this module. The exact target job ID is mandatory.

**Important limits:** The crash occurs after one batch has completed inference, not in the middle of an individual CUDA kernel. Retries rerun the entire job rather than resuming at image number 13. This is safe from partial result publication, but it does not demonstrate checkpoint resume or exactly once GPU execution.

## Requirements

* Windows PowerShell, Docker Desktop with GPU support, running API and MLflow from your existing deployment
* Local COCO128 dataset and YOLO11 Nano weights registered and mounted to the GPU worker
* No other active user and no queued/running jobs; do not run in production
* Backup the SQLite state volume before performing destructive failure testing
* No modifications to live server settings, deployed defaults, or existing Docker volumes

## Install and test

Save the attached ZIP in `C:\home\robotics_ai_ops_v1` and extract into that directory. Run:

```powershell
cd C:\home\robotics_ai_ops_v1
Expand-Archive .\robotops_inflight_recovery_v1.zip -DestinationPath . -Force
python -m pytest -q
```

Stop the normal worker after confirming the queue is idle, then rebuild it with the special **test only** worker module included:

```powershell
$compose = @('-f', 'compose.integration.yaml', '-f', 'compose.gpu.yaml')
docker compose @compose stop worker
docker compose @compose build worker
docker compose @compose up -d --no-deps worker
```

## Execute the failure injection

Run in the existing project directory:

```powershell
.\scripts\inflight_crash_probe.ps1
```

The script stops the regular worker, submits one new COCO128 job, launches a disposable worker targeting that exact job ID, and validates its exit at the third completed validation batch. It restores the regular worker in a `finally` clause, waits for recovery, and checks committed and uncommitted artifacts separately.

Expected final evidence:

* First attempt terminates with exit code `83` and log marker `RECOVERY_INFLIGHT_CRASH ... batches=3`
* The first attempt has an `inflight_fault_marker.json` file in its own private directory, but the job has no published result at that point
* Second worker claims the job after the first lease expires
* Final job is `succeeded` with `attempts=2`, `artifact_attempt=2`
* `inflight_recovery_verify` prints `"status": "PASS"` and confirms the published attempt does not contain the first attempt marker
* Events show `submitted`, two `claimed` entries, and `completed`

Do **not** delete the first attempt directory until the audit is complete. It is intentionally retained to demonstrate that incomplete artifacts were isolated.

## If the probe fails

If the probe exits with a code other than `83`, review its logs. If it never reaches the third batch, verify that COCO128 has enough validation images, the worker sees the CUDA device, and Ultralytics is the pinned version from `Dockerfile.gpu`. If the job is unexpectedly completed by another worker, ensure only the disposable worker was active during injection. If it remains `running`, check the worker is up and allow the lease to expire. Do not retry with a different job ID without first inspecting the existing job's status and artifacts.

## Engineering evidence

Keep the final job ID, event history, first attempt marker, successful second attempt result, model and container versions, and MLflow run. This demonstrates at least once execution, fenced result publication, and recovery from interruption during an actual GPU workload. These should be distinguished from image level checkpointing and distributed recovery, which this test does not implement.

