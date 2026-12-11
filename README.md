# Robotics AI Operations Platform

[![Python tests](https://github.com/Diluna98/robotics-ai-operations/actions/workflows/test.yml/badge.svg)](https://github.com/Diluna98/robotics-ai-operations/actions/workflows/test.yml)
[![Docker CPU integration](https://github.com/Diluna98/robotics-ai-operations/actions/workflows/docker-integration.yml/badge.svg)](https://github.com/Diluna98/robotics-ai-operations/actions/workflows/docker-integration.yml)

An operator supervised, single host platform for running robotics perception evaluations on a GPU, observing failures, and verifying controlled recovery. It combines a FastAPI control plane, a persistent SQLite queue, an independent Docker GPU worker, attempt scoped artifacts, MLflow tracking, incident diagnosis, and approval gated remediation.

**Project status:** Working engineering prototype validated on a Windows 11 workstation with Docker Desktop, WSL 2, and an NVIDIA RTX 4050 Laptop GPU.

**December 2026 validation:** One historical DataLoader failure and recovery, two isolated laboratory failure injections, and a fresh v3 versus v4 decision comparison on the historical incident. These results validate selected engineering behavior, not general agent accuracy. [Read the final report](docs/final_engineering_validation_2026_12_10.md).
## Visual walkthrough

This updated animation follows the current platform, from a registered evaluation job through incident detection, evidence retrieval, claim auditing and optional operator approved recovery.

<img src="docs/media/agentic_walkthrough.gif" alt="Animated six stage workflow: submit, execute, detect, investigate, audit, and operator controlled recovery" width="900">

Part 1: shows the core Robotics AI Operations workflow, where the system detects a failed AI workload, analyzes the incident, selects a recovery action, and verifies whether the workload recovers successfully.

https://github.com/user-attachments/assets/0f337225-ef4d-46d0-bf50-f89760719556

Part 2: shows the GPU Agent extension, where a local LLM investigates failures using system evidence and previous experiment results, forms grounded hypotheses, and recommends the next action without directly bypassing the platform’s execution controls.

https://github.com/user-attachments/assets/db0fc2af-6445-4def-9f2c-adb7b3769292

**What the steps mean:** The FastAPI API submits a registered workload to SQLite. The Docker worker runs it and commits its result. The supervisor records supported incident classifications. A local Research Assistant bridge can invoke the v3 investigator with bounded evidence tools or the v4 grounded investigator. The v5.2 auditor checks a saved v4 report for questionable claims. Only a separate, explicit operator approval can submit a constrained replacement job.

The investigator and auditor are advisory. A decision of `no_further_experiment` does not create a replacement job. The audit is not another LLM inference and does not establish causal truth.

The [original architecture animation](docs/media/architecture.gif) and [recorded recovery demonstration](docs/media/recovery_demo.mp4) cover the earlier queue, worker and operator approval workflow. They do not demonstrate the later Research Assistant bridge or causal audit.

For technical details, see the [evidence investigator](README_EVIDENCE_AGENT_V3.md), [grounded investigator](README_GROUNDED_AGENT_V4.md), [causal claim audit](README_CAUSAL_CLAIM_AUDIT.md) and [final engineering validation](docs/final_engineering_validation_2026_12_10.md).

## Optional agent, Slurm and kernel experiments

The optional local Ollama investigator and Research Assistant bridge support bounded v3 diagnostic evidence retrieval and v4 citation grounded investigation. The v5.2 deterministic audit examines stored explanations without making another model call or executing a proposed action. An independent operator must explicitly approve any eligible remediation before the normal worker runs it.

A separate single node CPU Slurm example and a Triton fused operator demonstration remain experiments, not production GPU cluster scheduling or a demonstrated kernel speedup. See the [experiment guide](README_AGENT_SLURM_KERNEL.md) and [Research Assistant integration](README_REUSE_GPU_AGENT.md).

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
| Agentic investigation | v3 bounded diagnostic tools, v4 citation grounded reports, and prior remediation awareness via the local Research Assistant bridge |
| Causal auditing | v5.2 deterministic advisory audit of report claims and unsupported comparisons |
| Evaluation | Multi incident capture and scoring harness; one historical GPU incident plus two isolated laboratory failure categories validated |

## System architecture

```mermaid
flowchart TB
    Client["Researcher or operator"]
    subgraph Control["Authenticated control plane and persistent state"]
        API["FastAPI control plane"]
        Jobs[("SQLite jobs and events")]
        Incidents[("Incident ledger")]
        Reports[("Investigation reports and remediation plans")]
        Audit["v5.2 causal claim audit"]
    end
    subgraph Execution["Evaluation and observability"]
        Worker["Independent Docker CPU or CUDA worker"]
        Artifacts[("Committed attempt artifacts and GPU telemetry")]
        Supervisor["Operations Supervisor"]
        Exporter["MLflow exporter"]
        MLflow[("MLflow server")]
    end
    subgraph Investigation["Local advisory investigator"]
        Bridge["Research Assistant bridge: v3 evidence tools or v4 grounding"]
        Ollama["Local Ollama model"]
    end

    Client -->|Submit or inspect| API
    API <--> Jobs
    Worker <--> Jobs
    Worker --> Artifacts
    Supervisor -->|Read job evidence| Jobs
    Supervisor -->|Record classification| Incidents
    API <--> Incidents
    API <--> Reports
    Exporter -->|Read terminal jobs| Jobs
    Exporter -->|Read committed data| Artifacts
    Exporter --> MLflow
    API -->|Request investigation| Bridge
    Bridge --> Ollama
    Bridge -->|Bounded read tools| API
    Bridge -->|Read historical run evidence| MLflow
    Bridge -->|Return report and citations| API
    API -->|Audit saved v4 report| Audit
    Audit -->|Advisory claim classifications| API
    Client -->|Separate operator approval| API
    API -->|Only approved candidate jobs| Jobs
```

**Execution boundary:** The API persists jobs but never performs model evaluation. The independent worker uses renewable leases and publishes one authoritative committed result. The MLflow exporter observes completed jobs, while the supervisor reads job evidence and writes a separate incident record.

**Reasoning boundary:** The v3 and v4 investigators are alternative calls through the local Research Assistant bridge and Ollama. Their diagnostic tools read the Operations API and MLflow. The v4 path checks evidence citations and experimental consistency. The v5.2 audit is a deterministic check on stored claims, not an independent LLM or a substitute for expert review.

**Authority boundary:** Neither the model nor the auditor can approve an intervention. Constrained replacement jobs require a separate operator credential and explicit acknowledgement. Verification checks candidate results and artifact provenance, not whether the suspected root cause has been proven.

The current engineering evidence covers one historical DataLoader recovery, two isolated laboratory failures, and a v3 versus v4 comparison on the historical case. It does not establish general investigator reliability, workload specific GPU energy gains or production readiness. See [architecture details](docs/architecture.md) and the [final validation report](docs/final_engineering_validation_2026_12_10.md).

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
