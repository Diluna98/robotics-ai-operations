# Architecture and engineering boundaries

## Responsibilities

The FastAPI control plane accepts registered dataset and model IDs, authenticates the client, creates durable jobs, and exposes status, incident, and remediation endpoints. It never evaluates GPU models. Jobs, attempts, and events live in a single host SQLite database using WAL and atomic claims.

An independent worker claims an available job, renews its lease, performs a YOLO annotation audit or Ultralytics validation, and publishes output from an isolated attempt directory only if its attempt and lease are still current. An interrupted or superseded worker can leave private artifacts but cannot publish them as the final result. Execution is at least once, not exactly once.

The optional GPU worker image includes CUDA enabled PyTorch. The GPU Compose overlay replaces the default worker service; it is not an additional parallel worker. GPU telemetry contains whole device `nvidia-smi` samples and cannot establish per job energy or isolated GPU utilization.

An independent MLflow exporter observes completed, committed results and records their metrics and selected artifacts. Failed exports do not change job success. An Operations Supervisor periodically scans job state without changing the jobs database and writes findings to a separate incident ledger.

The API hosts a remediation ledger. For supported failures, it constructs a constrained candidate job while preserving the original failure. A distinct operator key and explicit acknowledgement are required for submission. Verification inspects the replacement job metrics, attempt pointer, and committed `result.json`. No automated Docker memory reconfiguration or LLM infrastructure control exists.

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
