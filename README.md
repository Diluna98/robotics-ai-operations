# Robotics AI Operations Platform

A real API to worker vertical slice for managing robotics computer vision evaluations. This repository is a **deployable prototype**, not a production hardened cluster or a completed AMD GPU orchestration platform.

## What works today

* FastAPI service with API key authentication, idempotent submissions via an optional `Idempotency-Key` header, structured request schemas and a registered dataset/model catalog.
* Durable SQLite job queue with independent worker, renewable leases, reclaim after worker crashes, bounded attempts, and an event log.
* A useful YOLO format **annotation dataset audit** with class distribution, invalid boxes, orphan labels, and missing label statistics.
* Optional **real Ultralytics detection model validation** producing precision, recall, mAP50 and mAP50 to 95.
* GPU telemetry recording per job when `nvidia-smi` is available. These are **whole device** readings.
* Persistent results, Prometheus compatible job state counters, deterministic demo, unit/integration tests, GitHub Actions CI and CPU Docker Compose baseline.

## Quick start on Windows 11, PowerShell

From the project directory, separate from your existing `research_assistant` code:

```powershell
cd C:\home\robotics_ai_ops_v1
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
python -m pytest -q
python -m robotics_ai_ops.demo
```

The demo starts a real HTTP server, submits a job, runs a **separate worker process**, checks the stored result, and shuts down. Its images are synthetic fixtures. The result verifies plumbing and basic annotation checks, **not model accuracy or GPU inference**.

## Run the persistent service

Start the API in PowerShell window A:

```powershell
cd C:\home\robotics_ai_ops_v1
.\.venv\Scripts\Activate.ps1
$env:ROBOTOPS_API_KEY = "replace_with_your_own_random_secret_at_least_16_characters"
python -m uvicorn robotics_ai_ops.asgi:app --host 127.0.0.1 --port 8000
```

Start a worker in PowerShell window B:

```powershell
cd C:\home\robotics_ai_ops_v1
.\.venv\Scripts\Activate.ps1
python -m robotics_ai_ops.worker
```

Submit and inspect in PowerShell window C:

```powershell
cd C:\home\robotics_ai_ops_v1
.\.venv\Scripts\Activate.ps1
$env:ROBOTOPS_API_KEY = "replace_with_your_own_random_secret_at_least_16_characters"
python -m robotics_ai_ops.client submit --dataset demo_cones
python -m robotics_ai_ops.client list
python -m robotics_ai_ops.client status JOB_ID_FROM_SUBMIT
```

Results persist to `state/jobs.sqlite3` and `artifacts/JOB_ID/result.json`. An authenticated interactive API is available at http://127.0.0.1:8000/docs. API authentication uses the `X-API-Key` header. Never expose the HTTP service publicly without HTTPS, user access controls and an external security review.

## Run a real TurtleBot dataset audit

Prepare your data in the standard Ultralytics YOLO detection layout:

```
C:\datasets\tb4_cones\
  data.yaml
  images\val\frame001.jpg
  labels\val\frame001.txt
```

`data.yaml` example:

```yaml
val: images/val
names: [cone, drill]
```

Add a dataset ID to `config/catalog.json` under `datasets`:

```json
{"datasets":{"tb4_cones":{"root":"C:/datasets/tb4_cones","yaml":"data.yaml"}},"models":{}}
```

Restart API and worker after editing the catalog, and then submit:

```powershell
python -m robotics_ai_ops.client submit --dataset tb4_cones
```

The audit checks annotation integrity. To quantify model accuracy, see the next section.

## Validate a real object detection model

Install vision requirements on the machine with the GPU:

```powershell
python -m pip install -e ".[vision,test]"
python -c "import torch; print('CUDA available:', torch.cuda.is_available())"
```

Make model weights available locally, for example `C:/models/cone_detector.pt`. In `config/catalog.json`, add:

```json
{"datasets":{"tb4_cones":{"root":"C:/datasets/tb4_cones","yaml":"data.yaml"}},"models":{"cone_detector":{"path":"C:/models/cone_detector.pt"}}}
```

Restart services and submit, if CUDA is available:

```powershell
python -m robotics_ai_ops.client submit --dataset tb4_cones --kind yolo_val --model cone_detector --device 0
```

Or change `--device cpu` when CUDA is unavailable. The platform rejects arbitrary model paths submitted by an API caller. The worker runs `YOLO(local_model).val(data=registered_data_yaml, ...)` using Ultralytics. The resulting mAP scores measure detection accuracy on your selected validation dataset, not autonomous robot performance. Validate weights, dataset provenance and license before using third party assets. No model is downloaded automatically.

## Docker Compose CPU baseline

Copy `.env.example` to `.env`, replace the API key with a long unique secret, then run `docker compose up --build`. Only the HTTP API is exposed, bound to localhost. Named volumes retain SQLite data and result artifacts. The API and worker share a trusted catalog and local fixture volumes. This minimal image is a **CPU and dataset audit** deployment; it does not install GPU PyTorch or expose NVIDIA devices. Follow the [Docker Compose GPU documentation](https://docs.docker.com/compose/how-tos/gpu-support/) before enabling GPU workers on compatible hosts.

## Safety and operational boundaries

This version uses a single SQLite database on one shared host. Do not mount that database over an unreliable network filesystem or interpret it as a distributed cluster queue. A worker heartbeat renews job leases and a new worker reclaims abandoned jobs after expiry, but job execution is **at least once**, not exactly once. Model validation may be repeated after an abrupt crash. Registered datasets and model files are trusted administrator configuration, and jobs do not accept arbitrary shell commands or arbitrary file paths. API keys are single tenant; no separate user accounts or per user quotas exist. Workers do not implement time or GPU memory caps. The service has not yet been stress tested on real laboratory data, and it has no automated optimizer, incident agent, scheduler integration, or external user validation.

## How this grows into an industry engineering artifact

1. Run real TurtleBot camera model evaluations for a lab collaborator and collect actual usage feedback.
2. Add model artifact checksums, dataset versioning, execution environment capture, reproducible GPU containers, and long running soak tests.
3. Add structured Prometheus metrics, OpenTelemetry traces, alert rules, API rate limits, job cancellation and safe timeouts.
4. Extend to multiple workers and a durable server database such as PostgreSQL with explicit claim/lease semantics.
5. Integrate the existing scheduler and optimization controller only after capturing realistic job requests and operational constraints.
6. Document incidents, pull requests, code review, external user adoption and measured improvements. Never claim these before they happen.

See `docs/architecture.md`, `docs/acceptance.md`, and `docs/pilot_protocol.md` for engineering scope and real lab acceptance gates. Also read `SECURITY.md`.
