# Integrated local deployment runbook

This document describes the integrated repository. Historical `README_*.md` files record how individual stages were installed and may mention earlier limitations that have since been addressed.

## Modes

The default `compose.yaml` is a minimal local CPU demonstration. `compose.integration.yaml` runs the API, CPU worker, MLflow server, and exporter. Adding `compose.gpu.yaml` replaces the worker service with a CUDA enabled image. Adding `compose.ops.yaml` enables the read only incident supervisor. Adding `compose.shmtest.yaml` changes the GPU worker shared memory allocation from 1 GiB to 2 GiB for controlled local experimentation.

Use the overlay files together in the same Compose command. Do not separately start an additional worker against the same SQLite queue.

## Requirements

Python 3.11, Windows PowerShell, Docker Desktop with WSL 2 Linux containers, and Docker Compose. GPU execution additionally needs an NVIDIA GPU exposed to Linux containers, locally provisioned trusted model weights and a licensed dataset. No external model or dataset download is performed by `scripts/prepare_gpu_assets.py`.

## Configure secrets

```powershell
Copy-Item .env.example .env
# Replace both placeholders in .env with separate random secrets.
```

The API key needs at least 16 characters. The operator approval key must be at least 24 characters and different from the API key. Keep `.env` out of Git. The app binds API port 8000 and MLflow port 5000 to localhost; it is not protected for internet exposure.

## CPU integration

```powershell
$compose = @('-f','compose.integration.yaml')
docker compose @compose config --quiet
docker compose @compose up -d --build
docker compose @compose ps
```

The CPU worker supports dataset audit and integration tests, not CUDA YOLO evaluation.

## GPU and operations integration

First obtain an independently licensed local COCO128 dataset at `./datasets/coco128`, with a relative validation directory in `data.yaml`, and a trusted `./yolo11n.pt` weight file. Neither asset is committed. Then prepare the container catalog and verify GPU passthrough:

```powershell
python .\scripts\prepare_gpu_assets.py
$compose = @('-f','compose.integration.yaml','-f','compose.gpu.yaml','-f','compose.ops.yaml')
docker compose @compose config --quiet
docker compose @compose build worker
docker compose @compose run --rm --no-deps worker python -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
docker compose @compose up -d --build
docker compose @compose ps
```

If a larger DataLoader shared memory limit is needed for your *local* test, append `@('-f','compose.shmtest.yaml')` to `$compose` before starting the services. Do not assume that increasing shared memory establishes a root cause or that every host has enough available RAM.

## Submit and inspect a job

```powershell
$env:ROBOTOPS_API_KEY = ((Get-Content .env | Where-Object { $_ -like 'ROBOTOPS_API_KEY=*' }) -split '=', 2)[1]
python -m robotics_ai_ops.client submit --dataset coco128 --kind yolo_val --model yolo11n --device 0
# Supply the ID returned by submit:
python -m robotics_ai_ops.client status JOB_ID

docker compose @compose logs --tail 60 worker
docker compose @compose logs --tail 60 supervisor
```

Local endpoints are `http://127.0.0.1:8000/docs` and `http://127.0.0.1:5000`. Review incidents at `GET /v1/incidents` and remediation plans at `GET /v1/remediations` with the API key. The distinct operator key is needed only for approved remediation submissions.

## Data retention and rollback

Job, incident, and remediation records live in Docker state volumes. The MLflow exporter reads committed artifacts. Stop or recreate services without `down -v`. Before significant deployment changes, verify the job queue is idle and use SQLite's online backup API to preserve persistent databases. A worker restart may cause at least once job reexecution; existing successful result references remain fenced to their owning attempt.

See [architecture](architecture.md), [acceptance](acceptance.md), and the [real incident case study](case_studies/shared_memory_recovery.md).

