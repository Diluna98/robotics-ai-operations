> **Historical implementation note:** This document records an incremental development stage. Instructions to extract patch archives and statements about earlier untested features may be outdated. For the integrated repository, use [README.md](README.md) and [the current deployment runbook](docs/INTEGRATION.md).

# Shared memory incident diagnosis and controlled YOLO remediation

An additive change to the Robotics AI Operations Platform. This patch is based on the real error recorded in job `43bb7735ed6448b784a3733ff0b4fa88`:

```text
RuntimeError: DataLoader worker (pid 223) is killed by signal: Bus error. It is possible that dataloader's workers are out of shared memory. Please try to raise your shared memory limit.
```

The existing GPU memory remediation is preserved. The new category is `DATALOADER_SHARED_MEMORY_PRESSURE`, explicitly a hypothesis rather than a verified root cause. The proposed intervention is a *separate* YOLO evaluation with `workers=0`, which prevents multiprocess DataLoader workers. It does **not** modify GPU memory, Docker shared memory, or the original job. Approval requires the existing separate operator key. Verifying a result checks stored YOLO metrics and atomic artifact provenance. It does not by itself prove a shared memory root cause or improved throughput.

The earlier success on Docker with 2 GiB shared memory is supportive but not a controlled A/B demonstration, especially if other GPU pressure was different. Do not equate this type of failure with CUDA VRAM exhaustion.

## 1. Install locally, without stopping running services

Place `robotops_shared_memory_remediation_v1.zip` under `C:\home\robotics_ai_ops_v1`, then:

```powershell
cd C:\home\robotics_ai_ops_v1
Expand-Archive .\robotops_shared_memory_remediation_v1.zip -DestinationPath . -Force
python -m pytest tests/test_shm_remediation.py -q
python -m pytest -q
```

The package overlays only five source files, a new test file and this README. There are no database migrations and no changes to containers yet.

## 2. Verify an idle queue and preserve data

Run maintenance only on an isolated development deployment when no other researcher is submitting jobs. Inspect the active queue:

```powershell
$jobs = python -m robotics_ai_ops.client list | ConvertFrom-Json
$active = @($jobs.jobs | Where-Object { $_.status -in @('queued','running') })
$active | Select-Object id, status
if ($active.Count -ne 0) { throw 'Queue is not idle. Do not deploy.' }
```

You already created a SQLite backup in the previous step. If it is missing, follow your previously tested SQLite backup procedure in `docs/operations/controlled_remediation.md`. Do not copy a live SQLite database using a raw filesystem copy, and never run `docker compose down -v`.

Keep the `compose.shmtest.yaml` override from your successful 2 GiB test if it is still active. The following commands include that override when it exists:

```powershell
$compose = @('-f','compose.integration.yaml','-f','compose.gpu.yaml','-f','compose.ops.yaml')
if (Test-Path .\compose.shmtest.yaml) { $compose += @('-f','compose.shmtest.yaml') }
docker compose @compose config --quiet
docker compose @compose stop worker supervisor
```

## 3. Deploy just the affected services

```powershell
docker compose @compose build api supervisor worker
docker compose @compose up -d --no-deps --force-recreate api
docker compose @compose up -d --no-deps --force-recreate supervisor
docker compose @compose up -d --no-deps --force-recreate worker
docker compose @compose ps
```

Your API, MLflow and existing job/artifact volumes are preserved. The API and supervisor need the new classifier; the GPU worker needs the new Ultralytics argument. The tracker/MLflow images need no changes.

## 4. Reclassify the preserved real failure

The supervisor periodically rescans stored jobs. Trigger one scan now (read-only against the jobs database):

```powershell
docker compose @compose exec -T supervisor python -m robotics_ai_ops.ops_supervisor --once
$env:ROBOTOPS_API_KEY = ((Get-Content .env | Where-Object { $_ -like 'ROBOTOPS_API_KEY=*' }) -split '=', 2)[1]
$headers = @{ 'X-API-Key' = $env:ROBOTOPS_API_KEY }
$found = (Invoke-RestMethod -Uri 'http://127.0.0.1:8000/v1/incidents?state=open' -Headers $headers).incidents |
    Where-Object { $_.job_id -eq '43bb7735ed6448b784a3733ff0b4fa88' -and $_.code -eq 'DATALOADER_SHARED_MEMORY_PRESSURE' }
$found | Select-Object id, job_id, code, explanation, action | Format-List
if (@($found).Count -ne 1) { throw 'Expected one classified incident for the saved failure' }
```

An earlier `UNCLASSIFIED_FAILURE` incident may remain in history, but should be marked resolved after reclassification. A missing incident is a diagnostic issue; do not create fake production incidents.

## 5. Generate a proposal ONLY (no new job)

```powershell
$incidentId = $found.id
$plan = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/v1/incidents/$incidentId/remediation" -Headers $headers
$plan | Select-Object id, state, source_parameters, candidate_parameters, explanation | Format-List
```

Expected: plan state `PROPOSED`; source parameters `imgsz=960, batch=32, device=0`; candidate parameters have the same values with an additional `workers=0`. The first submission must be dry run only.

**Do not approve yet** until you have considered the environment. Your worker currently uses the 2 GiB shared memory override and you may have released the independent GPU memory reservation. Running `workers=0` in different conditions is a functional integration test, **not** proof that it fixes the original incident at 1 GiB. If you choose to validate causally later, compare under matched conditions in your isolated development environment, with sufficient host RAM and a separate operator approval.

## 6. Optional operator approved replacement (not part of initial deployment check)

After inspecting the plan, ensuring an idle development GPU, and making an explicit decision to submit the replacement:

```powershell
$operatorKey = ((Get-Content .env | Where-Object { $_ -like 'ROBOTOPS_OPERATOR_KEY=*' }) -split '=', 2)[1]
$operatorHeaders = @{ 'X-API-Key' = $env:ROBOTOPS_API_KEY; 'X-Operator-Key' = $operatorKey }
$approved = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/v1/remediations/$($plan.id)/approve" -Headers $operatorHeaders -ContentType 'application/json' -Body '{"acknowledge":true}'
$approved | Select-Object state, parent_job_id, candidate_job_id, candidate_parameters
```

Check the candidate job using `python -m robotics_ai_ops.client status ACTUAL_JOB_ID`, then:

```powershell
$verified = Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/v1/remediations/$($plan.id)/verify" -Headers $headers
$verified | Select-Object state, verification_note
```

`VERIFIED` means the replacement completed with valid numeric accuracy metrics and matching committed results and the worker recorded `workers_requested=0`. It does NOT mean the original error's root cause was conclusively established. Approval is idempotent and preserves the original failed job.

## 7. Rollback

If deployment fails, return the five modified source files to their earlier versions from version control or a saved backup, then rebuild and recreate only the affected services. Retain all named volumes. The new class does not require schema migrations and existing job parameters remain valid.

## Boundaries

* No LLM is used for classification. It is deterministic matching against a specific observed framework error.
* The supervisor does not have direct access to Docker's control socket. It recommends inspecting `/dev/shm` but does not automatically measure peak shared memory use.
* The new mitigation (`workers=0`) can reduce parallel data loading performance. It may help shared memory contention; it is not guaranteed to fix every bus error.
* Docker `shm_size` is intentionally an operator managed deployment configuration, not an action the API can apply.
* Reproducible causal conclusions require repeated trials with comparable job parameters, GPU contention, and shared memory limits.

