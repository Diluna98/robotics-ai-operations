# Local one-off test. This intentionally crashes a named evaluation process
# AFTER Ultralytics returns but BEFORE it can commit successful artifacts.
$ErrorActionPreference = 'Stop'
$compose = @('-f', 'compose.integration.yaml', '-f', 'compose.gpu.yaml')
$probeName = 'robotops_post_eval_crash_probe'
$created = $false
$jobId = $null
$observedCrash = $false

if (-not (Test-Path '.env')) { throw 'Missing .env API key' }
$env:ROBOTOPS_API_KEY = ((Get-Content .env | Where-Object { $_ -like 'ROBOTOPS_API_KEY=*' }) -split '=', 2)[1]
$existing = (python -m robotics_ai_ops.client list | ConvertFrom-Json).jobs
if (@($existing | Where-Object { $_.status -in @('queued', 'running') }).Count -gt 0) {
    throw 'Existing queued or running jobs detected. Use a disposable development deployment.'
}
if ((docker ps -a --filter "name=^/$probeName$" --format '{{.ID}}')) {
    throw "A container named $probeName already exists. Inspect it before retrying."
}

try {
    docker compose @compose stop worker
    if ($LASTEXITCODE -ne 0) { throw 'Cannot stop the regular worker' }
    $job = python -m robotics_ai_ops.client submit --dataset coco128 --kind yolo_val --model yolo11n --device 0 | ConvertFrom-Json
    $jobId = $job.id
    if (-not $jobId) { throw 'Job submission failed' }
    Write-Host "Crash during GPU evaluation test job: $jobId"

    docker compose @compose run -d --no-deps --name $probeName `
      -e "ROBOTOPS_POST_EVAL_CRASH_JOB_ID=$jobId" `
      -e 'ROBOTOPS_LEASE_SECONDS=12' `
      worker python -m robotics_ai_ops.post_eval_crash_probe_worker
    if ($LASTEXITCODE -ne 0) { throw 'Cannot launch crash probe' }
    $created = $true

    for ($i=0; $i -lt 180; $i++) {
        $running = (docker inspect $probeName --format '{{.State.Running}}' | Out-String).Trim()
        if ($running -eq 'false') { break }
        Start-Sleep -Seconds 1
    }
    if ($running -ne 'false') { throw 'Crash probe did not exit; inspect logs' }
    $code = (docker inspect $probeName --format '{{.State.ExitCode}}' | Out-String).Trim()
    $logText = (docker logs $probeName 2>&1 | Out-String)
    if ($code -ne '79' -or -not $logText.Contains('RECOVERY_POST_EVAL_CRASH')) {
        throw "Probe failed without reaching deliberate post evaluation crash. Exit code: $code; log: $logText"
    }
    $status = python -m robotics_ai_ops.client status $jobId | ConvertFrom-Json
    if ($status.status -ne 'running' -or $null -ne $status.result -or $status.attempts -ne 1) {
        throw 'Pre recovery check failed: first attempt unexpectedly published an outcome'
    }
    $observedCrash = $true
    Write-Host 'PASS: First evaluation produced outputs then crashed without publishing a result.'
}
finally {
    if ($created) { docker rm -f $probeName | Out-Null }
    docker compose @compose up -d --no-deps worker
}

if ($observedCrash -and $jobId) {
    for ($i=0; $i -lt 120; $i++) {
        $status = python -m robotics_ai_ops.client status $jobId | ConvertFrom-Json
        if ($status.status -in @('succeeded', 'failed')) { break }
        Start-Sleep -Seconds 1
    }
    $status | Select-Object id, status, attempts, error | Format-List
    if ($status.result) {
        $status.result | Select-Object artifact_attempt, artifact_dir, map50, map50_95 | Format-List
    }
    if ($status.status -ne 'succeeded' -or $status.attempts -ne 2 -or $status.result.artifact_attempt -ne 2) {
        throw 'Recovery failed: expected succeeded job with second attempt artifacts only'
    }
    $headers = @{ 'X-API-Key' = $env:ROBOTOPS_API_KEY }
    $events = Invoke-RestMethod -Uri "http://127.0.0.1:8000/v1/jobs/$jobId/events" -Headers $headers
    $events.events | Select-Object event, details | Format-Table -AutoSize
    Write-Host 'PASS: GPU evaluation recovered and published attempt 2 after post evaluation crash.'
}
