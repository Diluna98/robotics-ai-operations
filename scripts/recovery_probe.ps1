# Run from the project root using an activated Python virtual environment.
# This tests ONLY a freshly submitted COCO128 job and one temporary worker.
$ErrorActionPreference = 'Stop'
$compose = @('-f', 'compose.integration.yaml', '-f', 'compose.gpu.yaml')
$probeName = 'robotops_recovery_probe'
$probeCreated = $false
$interrupted = $false
$jobId = $null

if (-not (Test-Path '.env')) { throw 'Missing .env API key' }
$env:ROBOTOPS_API_KEY = ((Get-Content .env | Where-Object { $_ -like 'ROBOTOPS_API_KEY=*' }) -split '=', 2)[1]
$existing = (python -m robotics_ai_ops.client list | ConvertFrom-Json).jobs
if (@($existing | Where-Object { $_.status -in @('queued', 'running') }).Count -gt 0) {
    throw 'Existing queued or running jobs detected. Do not interrupt an active workload.'
}
if ((docker ps -a --filter "name=^/$probeName$" --format '{{.ID}}')) {
    throw "A container named $probeName already exists. Inspect it before retrying."
}

try {
    docker compose @compose stop worker
    if ($LASTEXITCODE -ne 0) { throw 'Could not stop the regular worker' }

    $job = python -m robotics_ai_ops.client submit --dataset coco128 --kind yolo_val --model yolo11n --device 0 | ConvertFrom-Json
    $jobId = $job.id
    if (-not $jobId) { throw 'Job submission failed' }
    Write-Host "Recovery probe job: $jobId"

    # The one-off container shares the same SQLite database and artifacts volumes.
    # Its short lease accelerates retry following the deliberate crash.
    docker compose @compose run -d --no-deps --name $probeName `
      -e "ROBOTOPS_RECOVERY_PROBE_JOB_ID=$jobId" `
      -e 'ROBOTOPS_RECOVERY_PROBE_HOLD_SECONDS=45' `
      -e 'ROBOTOPS_LEASE_SECONDS=12' `
      worker python -m robotics_ai_ops.recovery_probe_worker
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the one-off worker' }
    $probeCreated = $true

    $holding = $false
    for ($i=0; $i -lt 100; $i++) {
        $status = python -m robotics_ai_ops.client status $jobId | ConvertFrom-Json
        $logText = (docker logs $probeName 2>&1 | Out-String)
        if ($status.status -eq 'running' -and $status.attempts -eq 1 -and $logText.Contains('RECOVERY_PROBE_HOLD')) {
            $holding = $true
            break
        }
        if ($status.status -in @('succeeded', 'failed')) { break }
        Start-Sleep -Milliseconds 250
    }
    if (-not $holding) { throw 'Probe never entered its controlled hold. No crash was injected.' }

    # Abrupt termination is intentional; a graceful stop might allow completion.
    docker kill $probeName
    if ($LASTEXITCODE -ne 0) { throw 'Could not terminate the probe worker' }
    $interrupted = $true
    Write-Host 'Probe was terminated during its controlled hold.'
}
finally {
    if ($probeCreated) { docker rm -f $probeName | Out-Null }
    docker compose @compose up -d --no-deps worker
}

if ($interrupted -and $jobId) {
    # The first worker held a 12 second lease, so the regular worker can reclaim it.
    for ($i=0; $i -lt 100; $i++) {
        $status = python -m robotics_ai_ops.client status $jobId | ConvertFrom-Json
        if ($status.status -in @('succeeded', 'failed')) { break }
        Start-Sleep -Seconds 1
    }
    $status | Select-Object id, status, attempts, error | Format-List
    $headers = @{ 'X-API-Key' = $env:ROBOTOPS_API_KEY }
    $events = Invoke-RestMethod -Uri "http://127.0.0.1:8000/v1/jobs/$jobId/events" -Headers $headers
    $events.events | Select-Object event, details | Format-Table -AutoSize
    if ($status.status -eq 'succeeded' -and $status.attempts -eq 2) {
        Write-Host 'PASS: interrupted running job was reclaimed and completed on attempt 2.'
    } else {
        Write-Warning 'Recovery did not meet the acceptance criterion. Inspect worker logs and events.'
    }
}
