# Causal Claim Audit v5.2: structured evidence calibration

Scope: deterministic, read only claim audit and benchmark. This patch changes neither the Research Assistant bridge nor job execution, remediation authorization, database schema, API routes, Docker files or credentials.

## What the code verifies

The auditor now understands a bounded set of atomic claims naming **original job**, **stored candidate**, and **verified replacement**. It checks recorded `batch` and `imgsz` against the exact job or remediation plan, and records the source citation in the audit. An assertion that a candidate **retained** a parameter also checks that the original job had the same parameter. An assertion about a **verified** replacement additionally requires plan state `VERIFIED` and a candidate job ID. Absent source fields never establish an observed fact. A claim with additional clauses is split before classification.

Cautious explanations of DataLoader bus errors now include `compatible with /dev/shm pressure` and hypotheses about removal of worker subprocesses. For the latter, a verified candidate with `workers=0` is required. This is a plausible explanation, **not an established mechanism**, especially when the original worker count was not explicitly recorded.

Comparative claims about improved energy efficiency, energy consumption, or power require paired energy measurements under comparable conditions, a matched task, and a baseline. The currently exported MLflow metrics do not establish this. Such claims are flagged as `unsupported_comparison`, never automatically promoted to facts. Missing historical container shared memory telemetry also remains missing.

The auditor is a scoped lexical and structured record checker, not a general natural language theorem prover. Claims using unrecognized formulations are held as insufficiently supported.

## Evaluation provenance and results

All 75 claims in `causal_claims_v2.json` are now treated as **calibration**, because the user and assistant inspected their results. The new `benchmarks/causal_claims_v3.json` freezes 30 additional provisional examples (six per category) and reuses the historical evidence contexts. Those 30 were labeled by the assistant and frozen after writing the v5.2 code and development tests; they were scored once, with no further code tuning against those results. They are **not independently annotated or independently sourced incidents**.

| On the same frozen 30 claims | V5.1 | V5.2 |
| --- | ---: | ---: |
| Multiclass accuracy | 63.33% | 86.67% |
| Macro F1 | 0.6558 | 0.8646 |
| Precision when flagging a claim | 78.26% | 94.74% |
| Recall of flagged claims | 100% | 100% |
| False positive rate | 41.67% | 8.33% |

These are exploratory results on a small, assistant labeled dataset. The v5.2 auditor still misclassifies four claims, including hypotheses about CUDA allocation and worker subprocesses and comparisons about GPU power and energy consumption. We did **not** retune the implementation using those holdout results. Before claiming general audit accuracy, collect independently adjudicated claims from multiple incidents and withhold them from implementation development.

The visible earlier v2 calibration set scores 100% after these changes; that score is explicitly **not an independent validation result**.

## Run locally

Use the Operations Python interpreter explicitly to avoid accidentally executing the Research Assistant virtual environment:

```powershell
cd C:\home\robotics_ai_ops_v1
& .\.venv\Scripts\python.exe -m pytest -q
& .\.venv\Scripts\python.exe -m robotics_ai_ops.audit_benchmark evaluate --dataset benchmarks/causal_claims_v3.json --split holdout --output evaluation_results/causal_v52_frozen
& .\.venv\Scripts\python.exe -m robotics_ai_ops.audit_benchmark evaluate --dataset benchmarks/causal_claims_v3.json --split calibration --output evaluation_results/causal_v52_calibration
Get-Content evaluation_results\causal_v52_frozen\summary.json
```

The benchmark does not contact the LLM, MLflow or the GPU. Its reference scores and prediction CSVs are included in the patch ZIP for auditability. The two versions were evaluated against the same frozen corpus, with the same labels and contexts.

To recheck an existing grounded report with the new deterministic auditor, rebuild and recreate only the Operations API using the same Docker Compose configuration previously used for deployment, then call the original `POST /v1/agentic-grounding/{report_id}/audit` endpoint. Reaudit does not submit GPU workloads.

