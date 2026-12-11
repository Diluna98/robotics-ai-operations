# Causal Claim Audit v5.1: Evidence Audit Calibration

This update modifies only two existing modules in Robotics AI Operations and adds a new provisional benchmark corpus, two test files, and this documentation. It does not modify the Research Assistant bridge, live jobs, remediation policies, database schemas, API routes, Docker settings, or credentials.

## Why

The v5 auditor falsely flagged recorded job status, verified candidates, the workers setting, and cautiously expressed shared memory hypotheses. It could also conflate a measurement from one MLflow run with the status of another run.

## Changes

* Check simple job status and replacement status statements against their respective source records.
* Check candidate worker counts against the verified remediation plan.
* Require matching MLflow run identifiers for run specific metrics. A recorded peak memory claim that additionally says a run succeeded must have both the metric and a success status from the same run.
* Recognize `/dev/shm`, `plausible`, and `working hypothesis` as qualified hypothesis language only when a DataLoader bus error is recorded. Do not treat an intervention as proof of the cause.
* Split conjunctive statements into smaller assertions and never promote a compound claim to `observed` just because one part is verified.
* Preserve v5's rules for contradictory capacity claims, CUDA versus shared memory distinction, and unsupported causal comparisons.
* Set the audit version to `causal_claim_audit_v5_1`. Existing saved audit records can be recomputed by POSTing to the original audit route.

## Benchmark provenance

`benchmarks/causal_claims_v1.json` is unchanged. Its formerly held out examples were previously inspected, so v2 marks all 50 old examples as calibration only. The new `causal_claims_v2.json` contains 25 additional initially annotated holdout claims across several recorded and synthetic contexts. These cases were frozen after writing the calibration rules and scored once; the annotations were still authored by the assistant, not independently adjudicated by an expert.

One additional MLflow status field is included in the reconstructed context for the known successful run. Without a recorded same run status, the compound claim about a successful run and its memory peak is not verified. The added status is a reconstructed benchmark fact based on the recorded successful run, not a new live retrieval.

### Frozen new holdout comparison

| Metric | V5 | V5.1 |
| --- | ---: | ---: |
| Multiclass accuracy | 60% | 76% |
| Macro F1 | 0.6087 | 0.7671 |
| Flag precision | 68.18% | 75% |
| Flag recall | 100% | 100% |
| Flag false positive rate | 70% | 50% |

Both versions were evaluated on the *same* 25 new claims. The results are exploratory and corpus dependent; no expert adjudication or independent replication has been completed. Five valid claims were still flagged by v5.1. Do not use this as evidence of general diagnostic accuracy.

## Install on your Windows workstation

Download the patch ZIP and extract it, then use an explicit Operations virtual environment interpreter:

```powershell
cd C:\home\robotics_ai_ops_v1
$patch = Join-Path $env:TEMP "robotops_audit_v51_patch"
Expand-Archive "C:\Users\Work\Downloads\robotops_audit_v51_patch.zip" -DestinationPath $patch -Force
& .\.venv\Scripts\python.exe (Join-Path $patch "apply.py")
& .\.venv\Scripts\python.exe -m pytest -q
& .\.venv\Scripts\python.exe -m robotics_ai_ops.audit_benchmark evaluate --dataset benchmarks/causal_claims_v2.json --split holdout --output evaluation_results/causal_v51_holdout
& .\.venv\Scripts\python.exe -m robotics_ai_ops.audit_benchmark evaluate --dataset benchmarks/causal_claims_v2.json --split calibration --output evaluation_results/causal_v51_calibration
git diff --cached --check
```

The installer requires exactly the expected original v5 source files, rejects unstaged modifications to either target file, and preserves unrelated staged and untracked work. It does not make a commit or push to GitHub. If a source file has been independently edited, the installer refuses to overwrite it.

## Reaudit the historical report

After tests pass, rebuild the API image using your existing Compose configuration and recreate just the API container. Then run:

```powershell
$reportId = "48ad87bdb28e475296239a69"
$audit = Invoke-RestMethod -Method Post -Headers $headers -Uri "http://127.0.0.1:8000/v1/agentic-grounding/$reportId/audit"
$audit | Select-Object version,summary | ConvertTo-Json -Depth 10
```

This audits the *existing* grounded report. It does not contact the LLM, execute GPU jobs, approve remediation, or create new experimental proposals.

## Limits

The auditor remains a limited deterministic checker of specific claim forms. It cannot certify arbitrary causal inference, and the 25 new holdout examples do not establish generalization. The new run status evidence is benchmark reconstruction only. Future improvement should use source provenance, expert adjudication, diverse incidents, and predeclared evaluation methodology.

