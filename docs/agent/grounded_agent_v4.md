# Grounded GPU Investigator v4

This version adds a citation checked investigation path in addition to the v3
agent. It does not replace v3 or the deterministic rule based baseline.

## New endpoints

* `POST /v1/incidents/{incident_id}/grounded-investigate` invokes the host's
  authenticated `/v4/investigate` agent route, records its report and returns
  verified evidence references plus experiment assessment results.
* `GET /v1/agentic-grounding/{report_id}` retrieves persisted grounding and
  experiment checks. Both API routes require the existing API key.

The system separates three things:

1. **Exact value verification:** A cited job, remediation, or MLflow field
   must actually exist in the evidence catalog returned by a read only tool
   or in the originating incident bundle. The bridge checks every citation.
2. **Causal interpretation:** The model's summary and hypotheses are explicitly
   interpretations, not mechanically verified conclusions. A successful
   recovery is not proof of the reason for the original failure.
3. **Experiment suitability:** Numeric ranges, duplicated proposals, stated
   test condition contradictions, already observed runs and existing
   remediations are checked. Unsupported trials do not become candidates.

`no_further_experiment` is a valid agent decision and requires an empty list
of proposed experiments. The agent can still suggest a future controlled
experiment if the evidence leaves a relevant uncertainty. The system does
not supply an incident-to-remediation action table.

## What these checks do not prove

An exact citation proves only that a value matches a retrieved record. It
cannot prove that nearby freeform text is logically entailed by that record.
MLflow run status alone does not establish a causal contrast. Current Docker
memory readings cannot establish previous container settings. Model text
remains untrusted; code and operator permission determine executability.

MLflow comparisons require matching dataset, model, image size, device,
DataLoader workers, and batch where those values are present. Missing
parameters must not be interpreted as default values.

The bridge uses the same credentials and local network boundaries as v3.
It has no operator credential or general network request tool. A separate
read only Operations API credential is still recommended for production.

## Acceptance without a GPU job

After installing and running the local test suites, restart the host bridge,
then rebuild only the Operations API container. No worker restart is needed.

```powershell
$incidentId = "2d1887a4297618d4db9e7ae3"
$result = Invoke-RestMethod -Method Post -Headers $headers `
    -Uri "http://127.0.0.1:8000/v1/incidents/$incidentId/grounded-investigate"
$result | Select-Object disposition, decision, summary, grounding, experiment_checks, experiments |
    ConvertTo-Json -Depth 15
```

Expected platform disposition for the historical incident:
`EXISTING_PLAN_VERIFIED`, referencing the previously verified `workers=0`
recovery. This does not require the LLM to choose any particular incident
remediation action. Ideally the investigator selects
`no_further_experiment` when further testing would not add useful evidence.
The platform must block a second job regardless of the model's decision.

Do not print API keys, approval keys, or the bridge token in logs or chat.

