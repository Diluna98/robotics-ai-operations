# Architecture and engineering boundaries

## Responsibilities

The FastAPI control plane accepts registered dataset and model IDs, authenticates the client, creates durable jobs, and exposes status, incident, and remediation endpoints. It never evaluates GPU models. Jobs, attempts, and events live in a single host SQLite database using WAL and atomic claims.

An independent worker claims an available job, renews its lease, performs a YOLO annotation audit or Ultralytics validation, and publishes output from an isolated attempt directory only if its attempt and lease are still current. An interrupted or superseded worker can leave private artifacts but cannot publish them as the final result. Execution is at least once, not exactly once.

The optional GPU worker image includes CUDA enabled PyTorch. The GPU Compose overlay replaces the default worker service; it is not an additional parallel worker. GPU telemetry contains whole device `nvidia-smi` samples and cannot establish per job energy or isolated GPU utilization.

An independent MLflow exporter observes completed, committed results and records their metrics and selected artifacts. Failed exports do not change job success. An Operations Supervisor periodically scans job state without changing the jobs database and writes findings to a separate incident ledger.

The API hosts a remediation ledger. For supported failures, it constructs a constrained candidate job while preserving the original failure. A distinct operator key and explicit acknowledgement are required for submission. Verification inspects the replacement job metrics, attempt pointer, and committed `result.json`. No automated Docker memory reconfiguration or LLM infrastructure control exists.

## Local investigator and causal audit

The optional investigator is invoked by an authenticated Operations API request on an existing incident. The API sends bounded incident context to the locally hosted Research Assistant bridge, which uses a local Ollama model. V3 provides allowlisted diagnostic tools for jobs, events, incident history and MLflow runs. V4 additionally checks referenced evidence values and experiment consistency. The paths are alternatives, rather than sequential model passes.

Agent reports and proposals are persisted in the Operations ledger. The v5.2 causal claim auditor operates on a saved grounded v4 report using deterministic checks against available structured records. A successful evidence citation establishes a recorded value, not that a causal explanation is true. Audit flags are advisory, not automatically verified hallucinations.

The bridge's diagnostic API access is bounded to approved read operations. The model cannot select arbitrary URLs, shell commands or API credentials. No diagnostic report can bypass the existing operator credential, explicit acknowledgement, allowed remediation configuration and execution checks. The platform remains local, with no general production identity or tenancy controls.

The multi incident evaluation harness can inventory recorded failed jobs, retrieve partial existing reports and optionally replay diagnostics with an explicit confirmation flag. Historical incidents, isolated injected failures, and provisional claim benchmarks are labeled separately. The available data do not establish agent diagnosis accuracy across multiple real failure classes. See the [final engineering validation](final_engineering_validation_2026_12_10.md).

## Operational trust boundary

* Registered models, datasets, and mounted paths are controlled by an administrator. API callers cannot submit arbitrary shell commands or model file paths.
* A single shared API key protects endpoints. A different operator key protects approval. These are not substitutes for per user identities, role based access control, TLS, or rate limits.
* A PyTorch serialized weight file is executable input and must come from a trusted source.
* The service is intended for a local development workstation or a controlled private lab. MLflow is also bound to localhost.
* SQLite and artifact volumes must stay on the same host. Do not mount the SQLite queue across multiple hosts over an unreliable shared filesystem.
* Backups must use SQLite's online backup API. Do not delete named Docker volumes as part of routine rollback.

## Failure and consistency model

| Boundary | Guarantee or limitation |
| --- | --- |
| Job claims | Transactional state change and renewable lease |
| Worker crash | Reclaim after lease expiry, subject to bounded attempts |
| Model execution | May run more than once after interruption |
| Artifact commit | One authoritative committed attempt referenced by a succeeded database row |
| Incident detection | Evidence based classification, not a proof of root cause |
| Remediation submission | Separate job after explicit operator approval; idempotency limits duplicates |
| Remediation verification | Checks the candidate result and committed artifacts, not causal effectiveness |
| Metrics | Whole device GPU observations; no per request energy attribution |

## Known gaps

The platform has no PostgreSQL or multi host deployment, tenant authorization, hard resource limits, cancellation guarantee, complete dependency and asset hashes, pinned container digests, signed provenance records, or validated optimization policy. A real external lab pilot on held out robot data is still needed. See [acceptance gates](acceptance.md) and the [shared memory recovery case study](case_studies/shared_memory_recovery.md).

