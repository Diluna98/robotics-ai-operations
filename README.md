# Robotics AI Operations Platform

[![Python tests](https://github.com/Diluna98/robotics-ai-operations/actions/workflows/test.yml/badge.svg)](https://github.com/Diluna98/robotics-ai-operations/actions/workflows/test.yml)
[![Docker CPU integration](https://github.com/Diluna98/robotics-ai-operations/actions/workflows/docker-integration.yml/badge.svg)](https://github.com/Diluna98/robotics-ai-operations/actions/workflows/docker-integration.yml)

A local platform for executing robotics perception evaluations on a GPU, monitoring workloads, diagnosing selected failures, and recovering through operator approved actions.

Built with **Python, FastAPI, Docker, SQLite, MLflow, and NVIDIA CUDA**. Validated as an engineering prototype on a Windows 11 workstation with an RTX 4050 Laptop GPU.

## What it does

| Component | Role |
| --- | --- |
| FastAPI | Authenticated job submission, status, and operations endpoints |
| SQLite | Durable jobs, events, worker leases, and incident records |
| Docker workers | Independent CPU or GPU execution of registered workloads |
| MLflow | Experiment metrics and run tracking |
| Operations Supervisor | Detects and classifies supported runtime failures |
| Recovery workflow | Proposes bounded parameter changes, requires operator approval, and verifies replacement runs |

Supported evaluation workflows include dataset audits and Ultralytics YOLO detection validation. Artifacts are isolated by attempt and successful results are committed explicitly.

## Architecture

```mermaid
flowchart LR
    User[Operator] --> API[FastAPI]
    API <--> DB[(SQLite)]
    Worker[Docker worker] <--> DB
    Worker --> Artifacts[Run artifacts and telemetry]
    Supervisor[Operations Supervisor] --> DB
    DB --> Exporter[MLflow exporter]
    Artifacts --> Exporter
    Exporter --> MLflow[MLflow]
    User -->|Approve proposed recovery| API
```

The API coordinates work. The worker executes it. The supervisor records incidents, while recovery actions require separate operator authorization.

## Demonstration

![Core architecture animation](docs/media/architecture.gif)

[Watch the recorded recovery demonstration](docs/media/recovery_demo.mp4)

The demonstration shows the original job execution and operator approval workflow. It does not imply autonomous recovery or prove the underlying cause of an incident.

## Quick start

Requires Python 3.11 or newer.

```powershell
git clone https://github.com/Diluna98/robotics-ai-operations.git
cd robotics-ai-operations
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
python -m pytest -q
python -m robotics_ai_ops.demo
```

The local demo exercises the API, queue, and worker using fixtures. It is not a GPU performance benchmark.

## Docker deployment

Copy the configuration file and replace the example credentials with different, randomly generated secrets.

```powershell
Copy-Item .env.example .env
# Edit .env and set unique values for both keys.
docker compose -f compose.integration.yaml up -d --build
```

Open the API documentation at http://127.0.0.1:8000/docs and MLflow at http://127.0.0.1:5000. These services are intended for local use, not public network exposure.

For GPU evaluation, follow [the integration runbook](docs/INTEGRATION.md) and [GPU worker notes](README_GPU_WORKER.md). The GPU setup requires Docker GPU support, a trusted local model checkpoint, and a prepared dataset.

## Recorded recovery case

A YOLO evaluation encountered a PyTorch DataLoader bus error. The supervisor classified it as suspected shared memory pressure, and a constrained recovery plan changed the DataLoader worker count. After explicit approval, the replacement evaluation completed successfully.

This confirms the recovery workflow and output verification. It does not isolate a single root cause or demonstrate an accuracy or throughput improvement.

[Read the case study](docs/case_studies/shared_memory_recovery.md)

## Validation and limitations

The project includes Python tests, GitHub Actions checks, CPU Docker integration, and selected local GPU validation. The platform currently targets a single host with SQLite. GPU telemetry describes the whole device, not workload isolated energy consumption. It is an engineering prototype, not a production cluster scheduler.

See the [technical architecture](docs/architecture.md), [acceptance criteria](docs/acceptance.md), and [security boundaries](SECURITY.md) for implementation details and remaining limitations.
