# Evidence grounded GPU Investigator v3

This version adds read only Operations API and MLflow evidence retrieval to the
existing Research Assistant GPU agent. The original deterministic remediation
logic and earlier LLM routes remain available as baselines.

## Evidence available to the model

The agent may call `get_job_details`, `get_job_events`, `get_incident_history`,
`search_mlflow_runs`, `compare_mlflow_runs`, optional `inspect_runtime_resources`,
and the existing NVIDIA telemetry and process tools. The model can ask for a
comparison only between run IDs returned by its earlier search.

Tool execution is fixed in source. The model never chooses a URL, receives API
credentials, writes MLflow data, executes shell commands, or approves jobs.
Only the Operations API has the authority to create candidate jobs after
separate operator approval. An existing remediation prevents duplicate jobs.

## Changes to the Operations side

The incident bundle now supplies validated `incident_id` and `job_id` fields.
The existing `agentic-investigate` API route forwards them to the new host bridge
endpoint `/v3/investigate`. The previous `/v2/investigate` bridge endpoint is
retained for older experiments. This update also allows an agent to propose no
experiments when available evidence is already sufficient, while retaining the
same rules for approving any new experiment.

## Evidence limitations

MLflow currently stores model and dataset identifiers, request parameters,
execution metrics, and selected telemetry summaries for exported terminal jobs.
It does not capture an exhaustive Docker runtime configuration at historical
execution time. Current `/dev/shm` settings obtained from Docker are not proof
of the configuration when an old incident occurred. Missing MLflow runs may
reflect incomplete asynchronous export rather than absent evaluations.

A successful replacement confirms completion and verified artifact consistency,
not causality or statistical performance improvement. The selected MLflow runs
are observational unless experiments deliberately control nuisance variables.

## Credentials and private data

Run the Research Assistant bridge on the Windows host. Configure
`RA_ROBOTOPS_API_KEY` from the existing `ROBOTOPS_API_KEY` value, never from
`ROBOTOPS_OPERATOR_KEY`. Its access is limited in code to the listed GET routes.
The API key is not forwarded to the model. The current Operations API accepts
the same API key for reads and submissions, so network isolation and the code
allowlist are important. A dedicated read only server token is recommended for
a production deployment. MLflow should remain bound to loopback.

## Acceptance criteria

1. `GET /healthz` on the host bridge returns `{"status":"ok"}`.
2. The Operations API forwards agentic investigations to bridge v3.
3. The tool trace contains actual Operations API or MLflow evidence reads.
4. The investigator identifies prior verified remediation when retrieved.
5. A historic verified incident results in `EXISTING_PLAN_VERIFIED` and no new candidate job.
6. If MLflow is offline, the agent reports missing evidence instead of inventing a comparison.
7. A new approved experiment still requires the separate operator key.

Run the CPU tests locally before rebuilding the Docker API:

```powershell
python -m pytest tests/test_agentic_evidence_v3.py tests/test_agentic_diagnostics.py -q
```

