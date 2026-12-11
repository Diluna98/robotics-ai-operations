> **Historical implementation note:** This document records an incremental development stage. Instructions to extract patch archives and statements about earlier untested features may be outdated. For the integrated repository, use [README.md](README.md) and [the current deployment runbook](docs/INTEGRATION.md).

# Docker and MLflow integration: local Windows workstation

This update is additive. It does not replace the proven Windows CUDA worker or move existing records.

## What runs where?

`compose.integration.yaml` runs four Linux containers through Docker Desktop: API, CPU dataset audit worker, MLflow tracking server, and an asynchronous MLflow exporter. API jobs and model results persist in Docker named volumes. The MLflow exporter reads finished jobs from the queue, stores metrics, parameters and available result artifacts in MLflow, and retains retry state in the queue's SQLite database. An MLflow outage cannot turn a completed evaluation into a failed GPU job.

The current Docker worker does **not** install GPU PyTorch. Your previously completed YOLO GPU job remains in your Windows host database. You can export that historical job to the same MLflow server with the Windows Python exporter. Do not mix the Windows SQLite database and the container SQLite database via a network filesystem.

## Requirements

* Windows 11, Docker Desktop with Linux containers, WSL 2 backend.
* `docker --version` and `docker compose version` run from PowerShell.
* For Docker API port 8000, stop the previously running native API before starting Compose. The native worker should also be stopped to avoid confusion; they use separate queues.
* Use a long unique API key in `.env`, which is ignored by git. Local only, neither the API nor MLflow is protected for internet exposure.

## Install the patch

Extract the patch ZIP **into** `C:\home\robotics_ai_ops_v1`; it adds exporter, Compose configuration, and tests. Existing `src/robotics_ai_ops/evaluation.py`, original `compose.yaml`, and local dataset catalog are not modified.

```powershell
cd C:\home\robotics_ai_ops_v1
Expand-Archive .\robotops_docker_mlflow_v2.zip -DestinationPath . -Force
python -m pytest -q
```

## Create a local secret

If `.env` does not already exist:

```powershell
$bytes = New-Object byte[] 32
[Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
$key = [BitConverter]::ToString($bytes).Replace('-', '').ToLowerInvariant()
"ROBOTOPS_API_KEY=$key" | Set-Content .env -Encoding Ascii
```

If `.env` already exists, keep it and confirm it contains `ROBOTOPS_API_KEY` with at least 16 characters. Do not commit it.

## Deploy all four containers

```powershell
docker compose -f compose.integration.yaml config
docker compose -f compose.integration.yaml up -d --build
docker compose -f compose.integration.yaml ps
```

First build can download many Python packages. Open `http://127.0.0.1:5000` for MLflow, `http://127.0.0.1:8000/docs` for the Robotics AI API.

## Submit and trace a real audit job

Use your existing Windows `.venv` for the API client:

```powershell
$env:ROBOTOPS_API_KEY = ((Get-Content .env | Where-Object { $_ -like 'ROBOTOPS_API_KEY=*' }) -split '=', 2)[1]
python -m robotics_ai_ops.client submit --dataset demo_cones
python -m robotics_ai_ops.client list
docker compose -f compose.integration.yaml logs --tail 60 tracker
```

The new Docker database is separate from the previous host database. Find the new job ID in `list`, and inspect:

```powershell
python -m robotics_ai_ops.client status JOB_ID
```

The completed job appears as a run in the MLflow experiment named `robotics-ai-ops` after the exporter polls it.

## Export the existing Windows GPU evaluation job

To export your earlier successful YOLO evaluation, without rerunning the GPU:

```powershell
python -m pip install 'mlflow==3.7.0'
$env:MLFLOW_TRACKING_URI = 'http://127.0.0.1:5000'
python -m robotics_ai_ops.mlflow_exporter --once --db state\jobs.sqlite3 --artifacts artifacts
```

This reads the **Windows host** job database and uploads result metrics to the same MLflow server. The export state is recorded in a new `mlflow_exports` table inside the host database. This step does not modify job status or results. If the Windows database is stored somewhere else, replace `state\jobs.sqlite3` with the actual location.

## Verify persistence and outage handling

```powershell
docker compose -f compose.integration.yaml restart mlflow
docker compose -f compose.integration.yaml logs --tail 50 tracker
```

Reload MLflow and check the existing run remains. To stop the service without deleting data:

```powershell
docker compose -f compose.integration.yaml down
```

Never use `down -v` unless you intend to delete the service's **stored data**. Do not expose port 5000 or port 8000 publicly: authentication, TLS, per-user permissions, and audit controls are not yet production ready.

## GPU containers are a separate acceptance gate

Windows CUDA visibility in the host virtual environment is not enough. For GPU container deployment, first prove Docker's GPU runtime with a CUDA container. Docker's official instructions for Windows WSL 2 and Compose GPU reservations are linked below. Only then add a separate GPU worker image with CUDA PyTorch, mount the model and dataset paths at Linux container paths, and validate YOLO through the containerized worker. Do not use absolute Windows paths in `config/catalog.compose.json`.

* https://docs.docker.com/desktop/features/gpu/
* https://docs.docker.com/compose/how-tos/gpu-support/
* https://mlflow.org/docs/latest/tracking/server/

## Scope

This adds local deployment and asynchronous MLflow tracking to the current single-host prototype. It is not a distributed cluster or a production multi-tenant system. SQLite is intentionally shared between Docker services through one local named volume, not over a network mount. Export is at least once during crashes and metrics may duplicate on interrupted retries; MLflow runs are deduplicated by saved run ID and job tag. Only one exporter instance per database is supported.

