# Robotics AI Operations Platform

A local platform for running robotics and AI workloads on a GPU, detecting failures, investigating what happened, and recovering from failures in a controlled way.

The platform combines GPU workload execution, monitoring, failure detection, experiment tracking, an optional local LLM investigator, and operator controlled recovery.

The current prototype was tested on Windows 11 with Docker Desktop, WSL 2, and an NVIDIA RTX 4050 Laptop GPU.

## Visual walkthrough

### Part 1: Core Robotics AI Operations Platform

Part 1 shows the main recovery workflow.

A workload is submitted and executed on the GPU. If the workload fails, the platform detects the incident, analyzes the recorded evidence, proposes a recovery action, and verifies whether the replacement workload succeeds.

https://github.com/user-attachments/assets/0f337225-ef4d-46d0-bf50-f89760719556

### Part 2: GPU Agent Extension

Part 2 adds a local LLM based GPU investigation agent.

The agent reads system evidence and previous experiment results, investigates possible causes of the failure, forms evidence based hypotheses, and recommends what should happen next.

The agent cannot directly modify or rerun workloads. Recovery still requires the normal platform controls and operator approval.

https://github.com/user-attachments/assets/db0fc2af-6445-4def-9f2c-adb7b3769292

## How the platform works

The workflow is:

1. A user submits an AI workload through the API.

2. A Docker worker executes the workload on CPU or GPU.

3. The platform records logs, results, GPU telemetry, and experiment information.

4. If the workload fails, the supervisor creates an incident.

5. The GPU Agent can investigate the incident using recorded evidence.

6. The system can propose a safe recovery configuration.

7. An operator decides whether the recovery should be executed.

8. A new workload is submitted with the approved configuration.

9. The platform verifies whether the recovery succeeded.

## Main components

| Component | Purpose |
| --- | --- |
| FastAPI | Receives jobs and exposes platform operations |
| SQLite | Stores jobs, incidents, events, and reports |
| Docker Worker | Executes workloads independently |
| MLflow | Stores experiment results and metrics |
| Operations Supervisor | Detects and classifies supported failures |
| GPU Agent | Investigates failures using a local LLM |
| Audit Layer | Checks whether investigation claims are supported by evidence |
| Operator Approval | Controls whether a recovery job can actually run |

## System architecture

```mermaid
flowchart TB

    User["Researcher or Operator"]

    API["FastAPI API"]
    DB["SQLite"]
    Worker["Docker Worker"]
    GPU["GPU Workload"]
    Supervisor["Operations Supervisor"]
    MLflow["MLflow"]
    Agent["Local GPU Agent"]
    Audit["Claim Audit"]
    Approval["Operator Approval"]

    User --> API
    API --> DB

    DB --> Worker
    Worker --> GPU
    Worker --> DB
    Worker --> MLflow

    Supervisor --> DB

    API --> Agent
    Agent --> API
    Agent --> MLflow

    Agent --> Audit

    User --> Approval
    Approval --> API
```

The worker performs the actual workload execution.

The GPU Agent only investigates and recommends actions.

The operator remains responsible for approving recovery actions.

## GPU Agent versions

The repository contains several stages of the GPU investigation system.

### v3

v3 retrieves bounded diagnostic evidence from the Operations API and MLflow.

### v4

v4 improves grounding by checking evidence citations and experimental consistency before producing its investigation report.

### v5.2

v5.2 is not another LLM agent.

It is a deterministic audit that checks whether claims in a saved investigation report are properly supported by the available evidence.

These versions describe the evolution of the investigation component, not versions of the entire Robotics AI Operations Platform.

## Example failure and recovery

One tested GPU workload used YOLO validation with:

```text
image size: 960
batch size: 32
```

The workload failed with a PyTorch DataLoader bus error.

The platform recorded the incident and classified it as possible shared memory pressure.

A recovery configuration using:

```text
workers = 0
```

was proposed.

After operator approval, a replacement workload was executed successfully.

The platform verified that the replacement job completed and produced valid output artifacts.

This demonstrates controlled recovery.

It does not prove that the proposed change was the only cause of the recovery.

## What is currently implemented

The prototype currently supports:

1. Authenticated workload submission.

2. Persistent job tracking using SQLite.

3. Independent Docker based workload execution.

4. CPU and CUDA workload support.

5. GPU telemetry collection.

6. MLflow experiment tracking.

7. Failure detection and incident recording.

8. Controlled remediation proposals.

9. Operator approved recovery jobs.

10. Recovery verification.

11. Local LLM based GPU investigation.

12. Evidence grounded investigation reports.

13. Deterministic claim auditing.

14. Automated Python tests and GitHub Actions.

## Local development

Requirements:

```text
Python 3.11 or newer
```

Clone the repository:

```powershell
git clone https://github.com/Diluna98/robotics-ai-operations.git
cd robotics-ai-operations
```

Create the Python environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[test]"
```

Run the tests:

```powershell
python -m pytest -q
```

Run the local demo:

```powershell
python -m robotics_ai_ops.demo
```

The demo tests the API, job queue, and worker integration.

It is not a GPU performance benchmark.

## Docker deployment

Copy the environment file:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and replace the example API keys with your own values.

Start the platform:

```powershell
docker compose -f compose.integration.yaml up -d --build
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

MLflow:

```text
http://127.0.0.1:5000
```

## GPU workload

For GPU testing, the local machine must have Docker GPU support configured.

The project also expects local model and dataset files such as:

```text
yolo11n.pt
datasets/coco128
```

Prepare the GPU assets:

```powershell
python .\scripts\prepare_gpu_assets.py
```

Start the GPU configuration:

```powershell
$compose = @(
    "-f", "compose.integration.yaml",
    "-f", "compose.gpu.yaml",
    "-f", "compose.ops.yaml"
)

docker compose @compose up -d --build
```

Submit a YOLO validation workload:

```powershell
$env:ROBOTOPS_API_KEY = ((Get-Content .env | Where-Object { $_ -like 'ROBOTOPS_API_KEY=*' }) -split '=', 2)[1]

python -m robotics_ai_ops.client submit `
    --dataset coco128 `
    --kind yolo_val `
    --model yolo11n `
    --device 0
```

## Safety and execution control

The GPU Agent is advisory.

It can inspect evidence, analyze failures, and recommend actions.

It cannot independently approve or execute a recovery.

Recovery requires a separate operator approval step.

This keeps reasoning and execution separated.

## Current limitations

This is an engineering prototype.

It currently runs on a single host and uses SQLite.

It does not yet provide production scale GPU scheduling, multi host execution, multi user isolation, automatic infrastructure modification, or production level cluster management.

GPU telemetry currently represents the whole GPU device rather than energy consumption from an individual workload.

The current validation demonstrates the platform architecture and controlled recovery workflow. It does not claim general GPU failure diagnosis reliability or production readiness.

## Future direction

Future work includes:

resource aware workload management,

better workload level GPU tracing,

stronger resource isolation,

more failure scenarios,

larger robotics workloads,

controlled field testing,

and intelligent resource allocation.

A future research direction is to study whether resource aware recovery decisions can be improved using bounded rationality, resource rationality, or Active Inference.

## Repository structure

```text
src/robotics_ai_ops/
```

Main platform implementation.

```text
tests/
```

Automated tests.

```text
config/
```

Configuration examples.

```text
scripts/
```

Deployment, testing, and recovery utilities.

```text
docs/
```

Architecture documentation, validation reports, case studies, and experiment notes.

## Project goal

The goal of this project is not simply to report GPU failures.

The platform demonstrates a complete AI operations workflow:

```text
Run workload
      ↓
Monitor
      ↓
Detect failure
      ↓
Investigate
      ↓
Recommend recovery
      ↓
Operator approval
      ↓
Run replacement
      ↓
Verify recovery
```

The GPU Agent extends this workflow by adding evidence based local LLM reasoning while keeping execution under explicit system and operator control.

