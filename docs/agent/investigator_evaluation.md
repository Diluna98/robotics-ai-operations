# Multi incident GPU Investigator evaluation

This standalone Python module extends the already installed Robotics AI Operations v5.2 project. It does **not** change the researcher bridge, model prompts, remediation policy, Docker stack, existing auditor, or executable GPU jobs.

## Findings on the four known v5.2 errors

The four remaining frozen claim errors are already visible to the user and now constitute **development cases**. The report distinguishes mistaken observations, insufficiently recognized hypotheses and unsupported resource comparisons. Run:

```powershell
& .\.venv\Scripts\python.exe -m robotics_ai_ops.investigator_evaluation review-errors `
    --predictions benchmarks/v52_frozen_reference_predictions.csv `
    --output evaluation_results/investigator_eval/error_review.json
```

This produces four issue records without modifying the auditor or claiming a new evaluation result.

## Step 1: Discover actual incidents

Use the existing API key already used by the local Operations API:

```powershell
cd C:\home\robotics_ai_ops_v1
& .\.venv\Scripts\python.exe -m robotics_ai_ops.investigator_evaluation discover `
    --output evaluation_results/investigator_eval/real_incidents.json
```

Only locally served `GET /v1/incidents` and `GET /v1/jobs/{id}` are accessed. Results include only IDs, incident classes and empty review forms. The API's initial incident classes are **heuristics**, not ground truth. Up to 20 failed incidents are discovered. If none are available, the harness reports zero and does not invent examples.

## Step 2: Optional non invasive archive inspection

Populate `report_ids.v4` with a known stored v4 report ID if available. The included `benchmarks/investigator_example_manifest.json` has the already known real DataLoader incident and v4 report ID. Then:

```powershell
& .\.venv\Scripts\python.exe -m robotics_ai_ops.investigator_evaluation capture-stored `
    --manifest benchmarks/investigator_example_manifest.json `
    --output evaluation_results/investigator_eval/stored_captures
```

This uses read only GET endpoints. The API's GET grounding endpoint does **not** expose the tool trace, experiment list or complete saved v3 report. These fields are null, not backfilled. The saved claim audit must already exist for the same report. No model is run and no remediation is triggered. Files with matching incident names are not overwritten.

## Step 3: Live multi incident replay, OPTIONAL

Only after checking that the manifest contains the intended real incidents:

```powershell
& .\.venv\Scripts\python.exe -m robotics_ai_ops.investigator_evaluation capture-live `
    --manifest evaluation_results/investigator_eval/real_incidents.json `
    --output evaluation_results/investigator_eval/live_captures `
    --confirm-live
```

**Important:** This explicitly makes v3 and v4 LLM investigation calls where the API exposes those routes, creating persisted reports and consuming local LLM GPU compute, followed by a v5 claim audit of the v4 report. It does **not** approve experiments, submit workloads, verify remediations, or change job configurations. Use this only when the Research Assistant bridge and Ollama are running and you want to create diagnostic reports. It checks `/openapi.json` first, recording `route_unavailable` rather than attributing a missing v3 route to model failure. It makes at most two investigator calls and one audit call per incident. Repeated runs skip existing captured incident files.

**Do not run the live option on incidents without reviewing the inputs and expected computational cost.** The offline and archive options are sufficient to begin the study.

## Step 4: Independently label cases and score

The manifest initially uses `review.status = "unreviewed"`. After an independent researcher reviews source logs and metrics, fill the record:

```json
{
  "status": "reviewed",
  "reviewer": "reviewer identity",
  "evidence_refs": ["independent source pointer"],
  "expected_disposition": null,
  "expected_decision": "no_further_experiment",
  "expected_experiment_count": 0,
  "acceptable_experiments": [],
  "notes": "Why this was adjudicated"
}
```

Set an unknown reference field to `null` rather than guessing. The example is illustrative, **not an annotation of the included incident**. Do not equate remediation verification with proven causal correctness. Scoring counts an accuracy denominator only for fields with reviewer provided reference labels and actual version outputs.

```powershell
& .\.venv\Scripts\python.exe -m robotics_ai_ops.investigator_evaluation score `
    --manifest evaluation_results/investigator_eval/real_incidents.json `
    --captures evaluation_results/investigator_eval/live_captures `
    --output evaluation_results/investigator_eval/scored

Get-Content evaluation_results/investigator_eval/scored/summary.json
Import-Csv evaluation_results/investigator_eval/scored/cases.csv | Format-Table -AutoSize
```

For immediate verification without any network use the **one historical observation** in `benchmarks/investigator_historical_capture.json`, copy that one JSON file into an empty captures directory and score using `benchmarks/investigator_example_manifest.json`. Because the case is unreviewed, its diagnostic accuracy stays null. This is intentionally not a new experiment or a multiple incident evaluation.

## Interpretation and limitations

Measured fields include available tool call counts, number of proposed experiments, explicit decision, report status, audit flags, wall clock elapsed duration on new live calls, and verified citation count. The current API does not expose model token usage, so that value is null. A tool call count alone cannot show successful tool execution. Audit flag counts are not hallucination rates. The v5 LLM output is inherited from v4, so it is not an independent LLM sample. Real incident category diversity and independent references determine whether results are suitable for publication. For meaningful comparisons, pin model revisions, prompts and evidence snapshots, randomize replay order, repeat runs and report incident counts with confidence intervals.

