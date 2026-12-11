> **Historical implementation note:** This document records an incremental development stage. Instructions to extract patch archives and statements about earlier untested features may be outdated. For the integrated repository, use [README.md](README.md) and [the current deployment runbook](docs/INTEGRATION.md).

# Controlled worker crash recovery test

This test is intentionally isolated from normal production worker behavior. It adds a **separate module** for a one-off probe container. The standard `robotics_ai_ops.worker` is unchanged. The probe holds **one exact newly submitted job ID** after it has been claimed. The test script abruptly terminates the probe before evaluation begins and verifies that a normal worker can reclaim the job after the short lease expires.

Use a local development Docker deployment only. Do not run while other researchers have jobs queued or running. This exercise cannot guarantee exactly-once execution, nor does it test recovery after partial GPU output creation.

## Install

Copy this ZIP into `C:\home\robotics_ai_ops_v1`, then in activated PowerShell:

```powershell
cd C:\home\robotics_ai_ops_v1
Expand-Archive .\robotops_recovery_probe_v1.zip -DestinationPath . -Force
python -m pytest tests/test_recovery_probe_worker.py -q
# Only worker image changes. Leave database, API, MLflow and volumes intact.
docker compose -f compose.integration.yaml -f compose.gpu.yaml build worker
```

## Execute

```powershell
.\scripts\recovery_probe.ps1
```

Expected final outcome is `status = succeeded`, `attempts = 2`, and events containing `submitted`, two `claimed`, and `completed`. If the job does not meet this criterion, inspect `docker compose -f compose.integration.yaml -f compose.gpu.yaml logs --tail 100 worker` and the API events. The script restores the regular GPU worker even if the probe fails.

## Why a one-off probe?

Your YOLO validation is already completing in about five seconds, so manually watching its status and then stopping the worker is unreliable. The temporary probe deliberately holds exactly one job for 45 seconds. It uses a 12 second renewable lease so that, once killed, the regular worker can reclaim it shortly afterward. Its hold only applies to the **first** claim, so subsequent attempts are unaffected.

The job will leave the `running` state only when the regular worker reacquires it after lease expiry. No Docker volumes or existing job records are deleted. The probe container is removed at the end of the test; results remain in the existing database.

