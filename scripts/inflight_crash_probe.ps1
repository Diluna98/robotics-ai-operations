# Lab only: force a crash after YOLO validation has completed three batches.
# Never run against a shared or production job queue.
$ErrorActionPreference = 'Stop'
$compose = @('-f', 'compose.integration.yaml', '-f', 'compose.gpu.yaml')
$probeName = 'robotops_inflight_crash_probe'
$created = $false
$jobId = $null
$observedCrash = $false

if (-not (Test-Path '.env')) { throw 'Missing .env API key' }
$env:ROBOTOPS_API_KEY = ((Get-Content .env | Where-Object { $_ -like 'ROBOTOPS_API_KEY=*' }) -split '=', 2)[1]
if (-not $env:ROBOTOPS_API_KEY) { throw 'API key missing' }
$existing = (python -m robotics_ai_ops.client list | ConvertFrom-Json).jobs
if (@($existing | Where-Object { $_.status -in @('queued', 'running') }).Count -gt 0) {
    throw 'Queued or running jobs exist. Use an isolated development deployment.'
}
if ((docker ps -a --filter "name=^/$probeName$" --format '{{.ID}}')) {
    throw "A container named $probeName exists. Inspect it before retrying."
}

try {
    docker compose @compose stop worker
    if ($LASTEXITCODE -ne 0) { throw 'Could not stop the regular worker' }

    $job = python -m robotics_ai_ops.client submit --dataset coco128 --kind yolo_val --model yolo11n --device 0 | ConvertFrom-Json
    $jobId = $job.id
    if ($job.status -ne 'queued' -or -not $jobId) { throw 'Job submission failed' }
    Write-Host "In flight GPU recovery test job: $jobId"

    # The test worker must be run only for THIS job, on its first attempt.
    docker compose @compose run -d --no-deps --name $probeName `
      -e "ROBOTOPS_INFLIGHT_CRASH_JOB_ID=$jobId" `
      -e 'ROBOTOPS_LEASE_SECONDS=12' `
      worker python -m robotics_ai_ops.inference_crash_probe_worker
    if ($LASTEXITCODE -ne 0) { throw 'Could not launch the fault injection worker' }
    $created = $true

    $running = 'true'
    for ($i = 0; $i -lt 180; $i++) {
        $running = (docker inspect $probeName --format '{{.State.Running}}' | Out-String).Trim()
        if ($running -eq 'false') { break }
        Start-Sleep -Seconds 1
    }
    if ($running -ne 'false') { throw 'Fault injection worker did not exit; inspect its logs' }
    $code = (docker inspect $probeName --format '{{.State.ExitCode}}' | Out-String).Trim()
    $logs = docker logs $probeName 2>&1 | Out-String
    if ($code -ne '83' -or -not $logs.Contains('RECOVERY_INFLIGHT_CRASH')) {
        throw "No verified mid inference fault. Exit code: $code; logs: $logs"
    }

    $status = python -m robotics_ai_ops.client status $jobId | ConvertFrom-Json
    if ($status.status -ne 'running' -or $status.attempts -ne 1 -or $null -ne $status.result) {
        throw 'Pre recovery check failed: first attempt unexpectedly published or changed state'
    }
    $observedCrash = $true
    Write-Host 'PASS: Crash was injected after the third validation batch. No outcome was published.'
}
finally {
    if ($created) { docker rm -f $probeName | Out-Null }
    docker compose @compose up -d --no-deps worker
}

if ($observedCrash -and $jobId) {
    for ($i = 0; $i -lt 120; $i++) {
        $status = python -m robotics_ai_ops.client status $jobId | ConvertFrom-Json
        if ($status.status -in @('succeeded', 'failed')) { break }
        Start-Sleep -Seconds 1
    }
    $status | Select-Object id, status, attempts, error | Format-List
    if ($status.result) {
        $status.result | Select-Object artifact_attempt, artifact_dir, map50, map50_95 | Format-List
    }
    if ($status.status -ne 'succeeded' -or $status.attempts -ne 2 -or $status.result.artifact_attempt -ne 2) {
        throw 'Failed recovery: expected successful publication of second attempt'
    }

    # Verify both attempts' files from the same durable Docker volume. This
    # command does not create, modify, or delete job files.
    docker compose @compose exec -T worker python -m robotics_ai_ops.inflight_recovery_verify $jobId
    if ($LASTEXITCODE -ne 0) { throw 'Isolated artifact verification failed' }

    $headers = @{ 'X-API-Key' = $env:ROBOTOPS_API_KEY }
    $events = Invoke-RestMethod -Uri "http://127.0.0.1:8000/v1/jobs/$jobId/events" -Headers $headers
    $events.events | Select-Object event, details | Format-Table -AutoSize
    Write-Host 'PASS: Real YOLO validation was interrupted and safely retried on attempt 2.'
}
