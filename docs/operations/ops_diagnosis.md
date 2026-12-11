> **Historical implementation note:** This document records an incremental development stage. Instructions to extract patch archives and statements about earlier untested features may be outdated. For the integrated repository, use [README.md](README.md) and [the current deployment runbook](docs/INTEGRATION.md).

# Operational diagnosis supervisor, version 1

This update is additive to the already deployed Robotics AI Operations Platform. It creates a separate **read only job diagnostics supervisor**, an incident ledger, and authenticated incident API endpoints. It never submits jobs, changes worker leases, restarts containers, modifies GPU settings, or approves remediation. Incident classifications are hypotheses based on recorded evidence.

## What the supervisor observes

The supervisor scans the existing SQLite job table. It detects terminal execution failures, CUDA memory failures, missing GPU runtime, missing dependencies, invalid dataset paths, exhausted worker retries, expired leases, and unusually long queue waits. It also documents completed jobs that required a retry as informational recovery events.

Incidents are stored in a separate `incidents.sqlite3` database on the existing persistent `robotops_state` Docker volume. Each job and incident category pair has one stable incident ID. Repeated scans update the existing incident rather than creating duplicate alerts. Resolved incidents remain in the audit history.

The API adds read only endpoints:

* `GET /v1/incidents`
* `GET /v1/incidents?state=open`
* `GET /v1/incidents?state=resolved`
* `GET /v1/incidents/{incident_id}`

These endpoints require the existing `X-API-Key` authentication. The normal job API is unchanged.

## Install on your Windows development deployment

1. Ensure the system is not serving other researchers. Back up the job database if you have not done so for this deployment change. The supervisor does not modify job records, but restarting the API briefly interrupts job submission.
2. Save `robotops_ops_diagnostics_v1.zip` into `C:\home\robotics_ai_ops_v1` and extract:

   ```powershell
   cd C:\home\robotics_ai_ops_v1
   Expand-Archive .\robotops_ops_diagnostics_v1.zip -DestinationPath . -Force
   python -m pytest -q
   ```

3. Use the complete Compose stack to build the **API** and **supervisor** only. The CUDA worker and MLflow images are unchanged:

   ```powershell
   $compose = @("-f", "compose.integration.yaml", "-f", "compose.gpu.yaml", "-f", "compose.ops.yaml")
   docker compose @compose config --quiet
   docker compose @compose build api supervisor
   docker compose @compose up -d --no-deps --force-recreate api
   docker compose @compose up -d supervisor
   docker compose @compose ps
   ```

4. Read the supervisor logs:

   ```powershell
   docker compose @compose logs --tail 30 supervisor
   ```

   The log line `diagnostics_scan` should contain a count of scanned jobs. A nonzero findings count includes informational recovered jobs; it does not necessarily mean a current incident is open.

5. Retrieve incidents through the already authenticated API:

   ```powershell
   $env:ROBOTOPS_API_KEY = ((Get-Content .env | Where-Object { $_ -like "ROBOTOPS_API_KEY=*" }) -split "=", 2)[1]
   $headers = @{"X-API-Key" = $env:ROBOTOPS_API_KEY}
   Invoke-RestMethod -Uri "http://127.0.0.1:8000/v1/incidents" -Headers $headers | ConvertTo-Json -Depth 6
   ```

   Your earlier recovered jobs should appear with `code=RECOVERED_AFTER_RETRY` and `state=resolved`. This is a useful historical audit record, not an active failure alert.

## Additional operational checks

Query only open incidents:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/v1/incidents?state=open" -Headers $headers | ConvertTo-Json -Depth 6
```

Run a single scan manually **inside the supervisor container**:

```powershell
docker compose @compose exec -T supervisor python -m robotics_ai_ops.ops_supervisor --once
```

Do not run the scanner against the Windows `state` directory if your current jobs live in the Docker named volume. It would scan the wrong database. Use the container commands above.

## What this does not establish

* The incident codes are symptom classifications, **not verified root causes**.
* No automatic changes are applied to running jobs or deployed services.
* An incident may be missed when an error is not recorded by the job database, or when the supervisor itself is down.
* Scans are periodic and are not an event stream. Short lived queued states may not be observed.
* This is designed for a single host SQLite deployment. It does not provide production alert delivery, distributed event ordering, incident acknowledgement, tracing, or multi tenant access controls.
* If the job table exceeds 10,000 rows, the most recent 10,000 are scanned and old open incidents are not automatically resolved unless their jobs are included.

## Rollback

Stop only the new supervisor (`docker compose @compose stop supervisor`), then restore the previous API source and rebuild the API image if you need to remove the new API endpoints. The separate incident ledger is not consulted by the worker and may be left in the volume. Do not delete the job database, the artifact volume, or the MLflow volume.

