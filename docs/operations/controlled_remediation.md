> **Historical implementation note:** This document records an incremental development stage. Instructions to extract patch archives and statements about earlier untested features may be outdated. For the integrated repository, use [README.md](README.md) and [the current deployment runbook](docs/INTEGRATION.md).

# Controlled CUDA memory remediation v1

An additive update to Robotics AI Operations Platform. A recorded, terminal YOLO CUDA memory failure can lead to a proposed replacement job with half the original batch size. The original job, its artifacts and its history are left unchanged.

This is not automatic intervention. A separate operator credential and explicit acknowledgement are required to submit the replacement. No jobs are submitted by diagnosis or proposal creation.

## What the change adds

* Remediation plans stored in persistent `remediations.sqlite3` beside the job and incident databases.
* `POST /v1/incidents/{incident_id}/remediation` to propose a change for an open, genuine `GPU_MEMORY_EXHAUSTED` incident.
* `GET /v1/remediations` and `GET /v1/remediations/{plan_id}` for plan inspection.
* `POST /v1/remediations/{plan_id}/approve` to submit a distinct replacement with a separate operator key and `{"acknowledge":true}`.
* `POST /v1/remediations/{plan_id}/verify` to reconcile the candidate result against its original workload and check the committed artifact on disk.
* Idempotent candidate submission: repeating approval cannot create multiple replacement jobs, including after a crash between submission and saving the plan's new state.

The only permitted change is reducing a previously failed YOLO validation's batch size by half, with a minimum batch size of one. The job must have used GPU device 0, batch size 2 to 32, supported image size, and trusted registered model and dataset IDs. It must still be terminally failed with a recorded CUDA allocation error. Other failure categories are diagnosis only.

## Install on your Windows test machine

Copy `robotops_controlled_remediation_v1.zip` into `C:\home\robotics_ai_ops_v1`, then:

```powershell
cd C:\home\robotics_ai_ops_v1
Expand-Archive .\robotops_controlled_remediation_v1.zip -DestinationPath . -Force
python -m pytest tests/test_remediation.py -q
python -m pytest -q
```

Generate an independent operator key in `.env`, once only. Do not copy your existing API key:

```powershell
if (-not (Select-String -Path .env -Pattern '^ROBOTOPS_OPERATOR_KEY=' -Quiet)) {
    $bytes = New-Object byte[] 32
    [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($bytes)
    Add-Content .env "ROBOTOPS_OPERATOR_KEY=$([Convert]::ToBase64String($bytes))"
}
```

`.env` must remain private and excluded from Git. The approval endpoint refuses to submit if the operator key is missing, too short, or equal to the existing API key. The prototype still does not implement full operator accounts or role based access control.

## Backup and deploy only the API

Ensure the queue is idle and other researchers are not using the service. In PowerShell:

```powershell
$compose = @("-f", "compose.integration.yaml", "-f", "compose.gpu.yaml", "-f", "compose.ops.yaml")
python -m robotics_ai_ops.client list
New-Item -ItemType Directory -Force .\backups | Out-Null

docker compose @compose exec -T api python -c "import sqlite3; a=sqlite3.connect('/workspace/state/jobs.sqlite3'); b=sqlite3.connect('/workspace/state/jobs_before_remediation.sqlite3'); a.backup(b); b.close(); a.close()"
$apiId = (docker compose @compose ps -q api).Trim()
docker cp "${apiId}:/workspace/state/jobs_before_remediation.sqlite3" .\backups\jobs_before_remediation.sqlite3

docker compose @compose build api
docker compose @compose up -d --no-deps --force-recreate api
docker compose @compose ps
```

No new Compose services are needed. Neither the GPU worker, tracker, MLflow, nor supervisor code changes. The existing named volumes remain intact.

## Verify the endpoint without submitting a job

```powershell
$env:ROBOTOPS_API_KEY = ((Get-Content .env | Where-Object { $_ -like 'ROBOTOPS_API_KEY=*' }) -split '=', 2)[1]
$headers = @{ 'X-API-Key' = $env:ROBOTOPS_API_KEY }
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/v1/remediations' -Headers $headers | ConvertTo-Json -Depth 6
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/v1/incidents?state=open' -Headers $headers | ConvertTo-Json -Depth 6
```

If all your historical GPU jobs succeeded, **an empty list is correct**. The tests use isolated temporary SQLite fixtures to exercise an OOM incident; they do not manufacture a failure in your actual queue or exhaust GPU memory.

## When a real eligible OOM incident is recorded

Choose its ID from the supervisor's `open` incidents list. Request a plan, which is a dry run:

```powershell
$plan = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/v1/incidents/INCIDENT_ID/remediation' -Headers $headers
$plan | Format-List id, state, source_parameters, candidate_parameters, explanation
```

After inspecting the proposal and **explicitly deciding to approve** a new GPU evaluation:

```powershell
$operatorKey = ((Get-Content .env | Where-Object { $_ -like 'ROBOTOPS_OPERATOR_KEY=*' }) -split '=', 2)[1]
$operatorHeaders = @{ 'X-API-Key' = $env:ROBOTOPS_API_KEY; 'X-Operator-Key' = $operatorKey }
$approved = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/v1/remediations/$($plan.id)/approve" -Headers $operatorHeaders -ContentType 'application/json' -Body '{"acknowledge":true}'
$approved | Format-List state, parent_job_id, candidate_job_id, candidate_parameters
```

After that distinct job finishes:

```powershell
python -m robotics_ai_ops.client status $($approved.candidate_job_id)
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/v1/remediations/$($plan.id)/verify" -Headers $headers | ConvertTo-Json -Depth 6
```

`VERIFIED` means that the replacement completed and that its metrics, attempt pointer, and on disk `result.json` are internally consistent. It does **not** show equivalent accuracy to the failed job or guarantee that a lower batch size is globally optimal. Keep the original incident history and do not silently change a production default.

## Limitations and rollback

The remediation ledger and job queue are two separate SQLite databases, so cross database updates are not atomic. An idempotency key limits duplicate candidate submission across retries. The existing worker retains at least once execution semantics. Model and dataset IDs are validated but input asset hashes are not yet pinned. This is a local single operator design, not multi tenant authorization.

To roll back, restore the previous `api.py`, rebuild only `api`, and keep all named volumes and original job history. Never use `docker compose down -v` to roll back.

