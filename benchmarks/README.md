# Causal Claim Audit Evaluation

This evaluation targets the *Causal Claim Audit v5* in the existing Robotics AI Operations checkout. It is an exploratory engineering benchmark, not a peer reviewed validation or causal ground truth.

## Dataset

`causal_claims_v1.json` contains **50 initial human authored labels by the assistant**, balanced across five categories, with 25 development examples and 25 held out examples. Exactly 10 claims are assigned to each class. Claim texts include paraphrases of the real DataLoader incident from user supplied records and explicitly synthetic probes. The shared evidence fixture is based on the recorded failed job and the verified `workers=0` remediation. Synthetic statements are not presented as measured experiments.

Labels were assigned using the following rubric. They are **not independently adjudicated**:

| Label | Rubric |
| --- | --- |
| `observed` | Directly recorded factual value or event |
| `supported_hypothesis` | Plausible but explicitly uncertain mechanism consistent with observations |
| `insufficient_evidence` | Unsupported descriptive or causal assertion without necessary evidence |
| `contradicted` | Explicitly conflicts with an available authoritative job or remediation record |
| `unsupported_comparison` | Claims an effect or comparative trend without matched experimental controls |

**Labeling risk:** The dataset was authored with knowledge of the current audit's lexical rules. Even the holdout split is not an independent blinded test set. For research validity, have a reviewer independently adjudicate the annotations, add unseen incidents, freeze the holdout, preregister metrics and evaluate disagreements. The current report establishes an executable regression benchmark, not generalization.

## Offline evaluation

From the Robotics AI Operations checkout, after installing the patch:

```powershell
& .\.venv\Scripts\python.exe -m robotics_ai_ops.audit_benchmark evaluate --split all
& .\.venv\Scripts\python.exe -m robotics_ai_ops.audit_benchmark evaluate --split holdout --output evaluation_results/causal_holdout
```

This produces JSON summary and per claim predictions CSV. Outputs can be misleading if the model's labels and the annotation rubric differ; inspect disagreements rather than optimizing the rules against the holdout.

## Recorded version comparison

```powershell
& .\.venv\Scripts\python.exe -m robotics_ai_ops.audit_benchmark compare
```

`recorded_incident_summary.json` transcribes the user's observed v3, v4 and v5 results in this conversation. The reports were not obtained simultaneously. Only tool trace counts, proposal counts, v4 verified fact counts and v5 audit counts were available. **Latency and token counts are null**, not estimated. V5 audited the same V4 report; it did not perform a separate LLM inference. This historical comparison is descriptive only.

## Optional live same incident replay

Replay invokes two sequential **LLM investigations** and then **audits the newly stored V4 report** without an extra inference. Investigation routes may persist reports and advisory experiment proposals. They do **not** approve or execute new GPU jobs. Run only on a trusted local workstation with no other operator approval activity. Do not run this as unattended CI.

```powershell
cd C:\home\robotics_ai_ops_v1
$env:ROBOTOPS_API_KEY = ((Get-Content .env | Where-Object { $_ -like 'ROBOTOPS_API_KEY=*' } | Select-Object -Last 1) -split '=', 2)[1]
& .\.venv\Scripts\python.exe -m robotics_ai_ops.audit_benchmark capture `
    --incident-id 2d1887a4297618d4db9e7ae3 `
    --confirm-live `
    --output evaluation_results/live_comparison
Remove-Item Env:\ROBOTOPS_API_KEY
```

The capture only connects to a loopback Operations API, does not transmit the API key to Ollama, does not write the key into results, and contains *summaries* rather than raw incident logs. It records wall clock duration measured by the invoking client, and tool counts reported in the API trace. **Token counts remain null** until the Ollama client and bridge explicitly publish reliable prompt and completion token usage. A v5 duration is V4 inference plus the v5 audit duration, not a third independent LLM sample.

## Measurement limitations

1. A single historical incident is not a robust comparison of agents. Add at least 10 to 30 **different** incidents and repeat each under reproducible load conditions.
2. The current replay shares an incident ID, not a frozen immutable telemetry and MLflow snapshot. For exact same evidence comparisons, introduce a recorded snapshot tool adapter before a publication grade experiment.
3. Version 5 is not a new LLM investigator. It is the v4 investigator plus a deterministic causal audit.
4. A correctly labeled claim may be semantically complex; lexical rules alone may miss or misclassify it. Use expert labels for precision and recall claims.
5. Counting tools and elapsed wall clock time does not measure total GPU energy, inference tokens or investigator accuracy.
6. No unapproved remedial jobs are launched by these benchmark commands; do not extend their privileges to approval endpoints.

