# Evidence Seeking GPU Agent v2

This version uses the user's separate Research Assistant GPU agent to diagnose
incidents without a hardcoded incident-to-action decision table.

## What the agent may do

* Select from bounded read-only tools to inspect historical job configuration,
  events, previous remediation evidence, and live GPU telemetry and processes.
* Generate up to three competing hypotheses with explicit uncertainty.
* Propose up to three discriminating experiments, selecting among workers,
  batch, Docker shared memory, and observation.
* Return evidence provenance (historical record versus live snapshot).

The agent cannot call arbitrary shell commands or GPU benchmarks, approve
remediation, edit Docker, access operator credentials, or submit jobs.

## What the operations platform may do

* Validate schema and evidence provenance.
* Persist analyses and proposals in a new SQLite agentic ledger.
* Classify Docker shared memory changes and observation-only suggestions as
  MANUAL_REVIEW_ONLY; they cannot be executed through this API.
* Allow bounded, resource-reducing DataLoader worker or batch changes to be
  submitted as distinct YOLO validation jobs **only after separate operator
  authentication and explicit acknowledgement**.
* Use a unique idempotency key and block a second experimental candidate for
  the same original failed job within this ledger.
* Refuse a new experiment when a deterministic remediation already exists.

The model is NOT told which action belongs to an incident type. The original
`/v1/incidents/{id}/investigate` and deterministic remediation remain as
baselines for comparison. Slurm and Triton demos are independent.

## Installation

Apply both patch installers from the ZIP, first Research Assistant and then
Robotics AI Operations. Run the tests on both sides. Restart the Research
Assistant bridge and rebuild the Operations API container.

Keep the current private `ROBOTOPS_LLM_MODEL`, `ROBOTOPS_AGENT_BRIDGE_URL`,
`ROBOTOPS_AGENT_BRIDGE_KEY` and separate `ROBOTOPS_OPERATOR_KEY`.

## Usage

Start the existing bridge in `research_assistant_clean`:

```powershell
python -m research_assistant.agent.incident_bridge --bind 127.0.0.1 --port 8766
```

In the Operations terminal (assuming `$headers` contains the API key):

```powershell
$incidentId = '2d1887a4297618d4db9e7ae3'
$report = Invoke-RestMethod -Method Post -Headers $headers `
    -Uri "http://127.0.0.1:8000/v1/incidents/$incidentId/agentic-investigate"
$report | ConvertTo-Json -Depth 10
```

The historical incident already has a VERIFIED remediation. The new report
should disclose that prior intervention and **not** make a job runnable. Test
new proposals only on a separate, eligible failed experiment.

For an eligible NEW experiment, first inspect the exact proposed change and
resource consequences, then use an existing operator key plus the API key and
`{"acknowledge":true}` on:

`POST /v1/agent-experiments/{experiment_id}/approve`

That endpoint submits a new job; it does not demonstrate that a proposed
hypothesis was correct. After the candidate completes, call
`POST /v1/agent-experiments/{experiment_id}/verify` to validate metrics and
committed artifacts. Verification is not root-cause confirmation. Compare with successful baseline results and capture
metrics, execution time, peak GPU memory, and artifact provenance.

## Measurement protocol

Compare deterministic rules, an unconstrained-inference agent with bounded
tools, and optionally the resource rational selection policy using the same
incident examples. Track diagnosis quality, experiments required, recovery
rate, elapsed time, cost, unsafe or rejected proposals, and false root cause
claims. Separate historical evidence from current GPU telemetry. Run five or
more controlled repetitions per condition before discussing trends.

## Scope and limitations

Python tests do not establish live model reliability. Qwen3 inference, Docker
networking and actual approved candidate execution must be validated on the
workstation. A single completed trial does not establish a causal root cause.
No Slurm execution or automatic Docker configuration mutation is provided by
this update. Historical plan statuses reflect the stored record and are not
independently reverified here.

