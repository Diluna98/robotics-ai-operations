# Causal Claim Audit for Grounded GPU Investigator

This version adds a deterministic, conservative **audit of causal claims** to an
existing grounded v4 report. It does not make another Qwen3 call and does not
execute or approve a job. The previous v4 route remains available.

## Routes

* `POST /v1/agentic-grounding/{report_id}/audit` audits an existing persisted
  v4 report without rerunning the LLM or fetching MLflow data again.
* `GET /v1/agentic-claim-audit/{report_id}` retrieves the saved audit.
* `POST /v1/incidents/{incident_id}/audited-investigate` produces a new v4
  investigation and immediately audits the resulting stored report.

Every endpoint requires the ordinary Operations API key. Operator approval
keys are never available to this module.

The audit evaluates the summary and each hypothesis cause and support
statement independently. The classifications are `observed`,
`supported_hypothesis`, `insufficient_evidence`, `contradicted`, and
`unsupported_comparison`. Outputs include diagnostic reason codes,
linked citation identifiers when available, and review flags.

It checks for specific failure modes observed during development:

* Incorrectly labelling a recorded DataLoader bus error as a CUDA OOM exception.
* Confusing VRAM observations with Docker `/dev/shm` pressure.
* Claiming no prior recovery when a verified remediation is stored.
* Claiming batch 32 is universally impossible when a recorded verified
  replacement succeeded with batch 32 at the same image size and device.
* Inferring mAP change or worker invariance from incomparable runs.
* Treating a plausible shared memory hypothesis as a proven root cause.

**Important limitation:** This is a conservative lexical and structured
record audit, not a general natural language verifier or causal inference
engine. Exact citations prove recorded field values, not causal claims.
Unrecognized assertions remain `insufficient_evidence`. Classification of
`supported_hypothesis` means compatible with records, not experimentally
verified. Do not treat the number of flagged claims as a calibrated accuracy
score without human adjudication.

Existing experiment execution, approval, and verification code is unchanged.
The audit is advisory and never automatically changes the previous platform
remediation or existing experimental decisions.

## Run against the last stored v4 investigation without running Qwen3

```powershell
$reportId = "48ad87bdb28e475296239a69"
$audit = Invoke-RestMethod -Method Post -Headers $headers `
    -Uri "http://127.0.0.1:8000/v1/agentic-grounding/$reportId/audit"
$audit.summary | ConvertTo-Json -Depth 10
$audit.claims | Select-Object label, classification, code, reason | Format-Table -Wrap
```

Retrieve the persisted result:

```powershell
Invoke-RestMethod -Headers $headers `
    -Uri "http://127.0.0.1:8000/v1/agentic-claim-audit/$reportId" |
    ConvertTo-Json -Depth 12
```

## Test and deployment

```powershell
cd C:\home\robotics_ai_ops_v1
python -m pytest tests/test_causal_claim_audit.py -q
python -m pytest -q
$compose = @("-f", "compose.integration.yaml", "-f", "compose.gpu.yaml", "-f", "compose.ops.yaml")
if (Test-Path .\compose.shmtest.yaml) { $compose += @("-f", "compose.shmtest.yaml") }
docker compose @compose build api
docker compose @compose up -d --no-deps --force-recreate api
```

This update changes only the Operations API. Do not reinstall the Research
Assistant, restart the GPU bridge, or alter any `.env` value for this audit.

