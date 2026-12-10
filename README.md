# Robotics AI Operations Platform

[![Python tests](https://github.com/Diluna98/robotics-ai-operations/actions/workflows/test.yml/badge.svg)](https://github.com/Diluna98/robotics-ai-operations/actions/workflows/test.yml)
[![Docker CPU integration](https://github.com/Diluna98/robotics-ai-operations/actions/workflows/docker-integration.yml/badge.svg)](https://github.com/Diluna98/robotics-ai-operations/actions/workflows/docker-integration.yml)

An operator supervised, single host platform for running robotics perception evaluations on a GPU, observing failures, and verifying controlled recovery. It combines a FastAPI control plane, a persistent SQLite queue, an independent Docker GPU worker, attempt scoped artifacts, MLflow tracking, incident diagnosis, and approval gated remediation.

**Project status:** Working engineering prototype validated on a Windows 11 workstation with Docker Desktop, WSL 2, and an NVIDIA RTX 4050 Laptop GPU.
## Visual walkthrough

The animated architecture walkthrough highlights the API, durable queue, independent workers,
experiment tracking, incident diagnosis and operator approved recovery.

<img src="docs/media/architecture.gif" alt="Animated Robotics AI Operations Platform architecture" width="360">

https://github.com/user-attachments/assets/4b2acbf8-e311-49f5-8563-3f4614cb5f49

## Optional LLM, Slurm and kernel experiments

A local Ollama investigator or the existing Research Assistant GPU agent can review a recorded incident and advise one of the
existing constrained remediations. Proposed actions still require a distinct
operator key before the normal worker runs a replacement. An optional single
node CPU Slurm container demonstrates an actual batch launcher. A separate
Triton fused operator demonstration checks correctness and measures latency,
including a regression comparator. These are experimental and are not an
unattended infrastructure agent, a GPU Slurm cluster or a validated kernel
speedup. [Setup and test guide](README_AGENT_SLURM_KERNEL.md). [Reuse your GPU agent](README_REUSE_GPU_AGENT.md).

## What is implemented

| Capability | Current implementation |
| --- | --- |
| Job API | Authenticated submissions and status queries; registered dataset and model IDs; optional idempotency |
| Execution | Independent worker for dataset audits or Ultralytics YOLO detection validation; CUDA capable container option |
| Durability | Persistent SQLite job states, attempt counts, worker leases, heartbeats, and bounded recovery |
| Artifacts | Isolated attempt directories and a committed result pointer; unsuccessful attempts cannot publish a successful result |
| Observability | Job events, whole device GPU telemetry, MLflow export, and a periodic Operations Supervisor |
| Diagnosis | Conservative rule based classification of recorded failures, including CUDA memory and PyTorch DataLoader bus errors |
| Remediation | A proposed replacement job with reduced batch size or `workers=0`, requiring a distinct operator credential and explicit acknowledgement |
| Verification | Replacement job metrics and committed artifact provenance checks; original failed job retained |
| Testing | Python unit and integration tests plus GitHub Actions on Ubuntu and Windows; live GPU validation performed on one workstation |

## System architecture

```mermaid
flowchart LR
    Client["CLI or HTTP client"] --> API["FastAPI control plane"]
    API <--> Jobs[("SQLite jobs and events")]
    Worker["Independent CPU or GPU worker"] <--> Jobs
    Worker --> Artifacts[("Attempt artifacts")]
    Supervisor["Periodic supervisor"] --> Jobs
    Supervisor --> Incidents[("Incident ledger")]
    API <--> Incidents
    API <--> Plans[("Remediation plans")]
    API -->|Approved replacement| Jobs
    Tracker["MLflow exporter"] --> Jobs
    Tracker --> Artifacts
    Tracker --> MLflow["MLflow server"]
```

The API never runs model evaluation. The supervisor classifies evidence and records incidents but does not execute corrective actions. The operator must approve a proposed replacement. Worker execution has **at least once** semantics; only one attempt may commit the authoritative result.

See [architecture and design boundaries](docs/architecture.md).

## Verified operational case

A real Docker YOLO validation with image size 960 and batch size 32 failed with a PyTorch DataLoader bus error while a separate process reserved GPU memory. The original worker container had a 1 GiB shared memory limit. A subsequent run with a 2 GiB limit succeeded. The incident supervisor classified the original error as `DATALOADER_SHARED_MEMORY_PRESSURE` and a remediation proposal changed only the DataLoader setting to `workers=0`. After explicit approval, the replacement evaluation succeeded and the plan reached `VERIFIED`.

**Interpretation:** The system verified a successful recovery execution with matching output provenance. The error indicates possible shared memory pressure; the experiments do **not** isolate the root cause or prove that either intervention independently caused recovery. They do not prove a throughput or accuracy improvement. The COCO128 sample is an integration workload, not an independent model benchmark.

[Read the incident case study](docs/case_studies/shared_memory_recovery.md).

## Local development

Requires Python 3.11 or newer. From PowerShell:

```powershell
git clone https://github.com/Diluna98/robotics-ai-operations.git
cd robotics-ai-operations
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
python -m pytest -q
python -m robotics_ai_ops.demo
```

The demo validates API, persistent queue, and worker integration using local fixtures. It does not benchmark GPU inference.

## Docker deployment

**CPU integration stack:** copy the example environment file, replace the example credentials with unique random secrets, and start the API, worker, MLflow server, and exporter:

```powershell
Copy-Item .env.example .env
# Edit .env and replace BOTH example keys with different random secrets.
docker compose -f compose.integration.yaml up -d --build
```

Open the API documentation at [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) and MLflow at [http://127.0.0.1:5000](http://127.0.0.1:5000). These ports are intentionally bound to localhost. Do not expose this deployment to an untrusted network.

**GPU integration stack:** prerequisites are Docker Desktop GPU passthrough, a trusted local `yolo11n.pt` file at the project root, and a local `datasets/coco128` directory containing images and `data.yaml`. These assets are not included in Git. Review their licenses and provenance; do not download or execute untrusted model weights. Then:

```powershell
python .\scripts\prepare_gpu_assets.py
$compose = @("-f", "compose.integration.yaml", "-f", "compose.gpu.yaml", "-f", "compose.ops.yaml")
docker compose @compose config --quiet
docker compose @compose up -d --build
$env:ROBOTOPS_API_KEY = ((Get-Content .env | Where-Object { $_ -like 'ROBOTOPS_API_KEY=*' }) -split '=', 2)[1]
python -m robotics_ai_ops.client submit --dataset coco128 --kind yolo_val --model yolo11n --device 0
```

To test the larger shared memory configuration used in the case study, add `-f compose.shmtest.yaml` to the Compose files before creating the worker. The default GPU overlay requests 1 GiB of shared memory; the optional override requests 2 GiB. Observe system RAM pressure and keep this experiment local. Use `docker compose @compose ps` and the client `status` command to inspect progress. Do not create a second worker by launching the base and GPU stacks independently against the same queue.

[Current integration runbook](docs/INTEGRATION.md) · [GPU worker notes](README_GPU_WORKER.md) · [Security boundaries](SECURITY.md)

## Incident handling and operator approval

1. The supervisor scans recorded jobs and writes a classified incident when supported by the evidence.
2. An authenticated operator requests a remediation proposal; this does not execute anything.
3. The proposal states the original parameters and an eligible, constrained change.
4. A separate operator credential and `{"acknowledge":true}` are required to submit a distinct replacement job.
5. The verification endpoint checks metrics and the committed artifact pointer, and records `VERIFIED` or a non successful state.

See [shared memory remediation details](README_SHARED_MEMORY_REMEDIATION.md) and [CUDA memory remediation details](README_CONTROLLED_REMEDIATION.md). Configuration requires `ROBOTOPS_API_KEY` and a different `ROBOTOPS_OPERATOR_KEY`. The latter is necessary for approval, not for read only diagnosis.

## Tests, scope, and limitations

Run `python -m pytest -q` locally or review the [GitHub Actions runs](https://github.com/Diluna98/robotics-ai-operations/actions). CI tests application logic on Windows and Ubuntu. A separate CPU Docker integration workflow starts the API, worker, SQLite and MLflow services, submits a real fixture audit, and verifies the tracked result. Neither workflow provides an NVIDIA GPU or reproduces the recorded live incident. Published GPU metrics are from a single development workstation. See [CI validation details](docs/ci.md).

This prototype uses one shared host and SQLite. There are no multi tenant identities, GPU admission controls, hard job execution limits, automatic Docker configuration changes, validated cross host scheduling, or learned / Active Inference remediation policies. GPU telemetry represents **whole device samples**, not isolated job energy or utilization. MLflow and the API are not ready for public network exposure. No independent laboratory adoption or full robotics data pilot is claimed.

[Acceptance evidence and remaining gates](docs/acceptance.md) · [Lab pilot protocol](docs/pilot_protocol.md)

## Roadmap

Improve reproducible asset and environment provenance, retention and backup procedures, Windows and Linux test parity, resource isolation, workload level tracing, and controlled field validation. Once reliable baselines are established, evaluate resource aware remediation decisions against simple rules using recovery success, latency, memory pressure, and operator intervention cost. Potential research connections to bounded rationality and Active Inference remain future work, not implemented capabilities.

## Repository contents

`src/robotics_ai_ops/` contains the integrated application. `tests/` contains automated tests. `config/` contains trusted catalog examples. `scripts/` contains local deployment and recovery probes. `docs/` contains current architecture, acceptance, and case study material. Root `README_*.md` files retain incremental implementation notes; their ZIP installation instructions are historical and are not necessary for a fresh clone.

Model weights, datasets, local credentials, runtime databases, telemetry, and historical development ZIP bundles are deliberately excluded from version control.
