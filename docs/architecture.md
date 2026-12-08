# Architecture and engineering decisions

## Data flow

1. Client submits a registered dataset ID and evaluation kind through authenticated HTTP.
2. API writes a queued record and event to local SQLite with WAL enabled.
3. Independent worker acquires the oldest available job in a short SQLite transaction, recording an owner and lease expiry.
4. A heartbeat renews the lease while the evaluator audits labels or invokes Ultralytics detection validation.
5. Worker writes telemetry CSV and a JSON result in a per job artifact directory, then transitions the database record.
6. Client polls status or retrieves the result and events. API never runs GPU workloads.

## Trust boundary

The API cannot execute arbitrary commands. Caller chooses IDs only; an administrator controls the catalog and mounts. The catalog is loaded at process startup and all services require restart after registry changes. API key is mandatory and must be at least 16 characters, and is verified with constant time comparison. Only use on localhost or an appropriately secured private network.

## Durability and concurrency

SQLite writes use `BEGIN IMMEDIATE` for atomic job claims. The worker may die before result commit; lease renewal stops and the next worker can reclaim the job after the timeout. A per job directory isolates artifacts. Because evaluator execution is not transactional, the model can run twice if the worker crashes or loses its lease. This version provides at least once execution with single winner database finalization, not exactly once execution.

## Reproducibility

Audit records class counts, box validation issues and elapsed time. Model validation records mAP and parameters. However, the system currently does not capture code revision, model hash, dataset manifest, CUDA runtime or GPU model per job in a signed provenance record. These are necessary before publishing comparative accuracy or performance claims.

## Roadmap

Replace SQLite with PostgreSQL when multiple hosts are needed; add enqueue idempotency, job timeout controls, trace correlation and real user authorization; add a proper GPU worker image and CI validation of its CUDA setup; integrate a genuine workload optimization agent after verifying observation and rollback.
