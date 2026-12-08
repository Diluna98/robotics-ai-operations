# Engineering acceptance evidence and outstanding gates

These entries distinguish automated tests, locally observed GPU execution, and work that has not been demonstrated. Passing unit tests does not establish production reliability.

| Capability | Evidence and status |
| --- | --- |
| Authenticated API and trusted catalog | Automated tests in `tests/test_api.py` and `tests/test_catalog.py` |
| Durable queue, lease, retry behavior | Automated queue and worker tests; local worker termination and reclaim probe reported successful |
| Annotation audit | Automated tests with isolated fixtures |
| CUDA YOLO model validation in Docker | Completed on a Windows 11 workstation with NVIDIA RTX 4050 and Docker GPU passthrough |
| Atomic attempt artifact publication | Automated tests and local controlled crash probes; only a committed attempt is authoritative |
| MLflow exporter | Automated tests and local integration deployment |
| Incident classification | Automated tests; real PyTorch DataLoader bus error classified as `DATALOADER_SHARED_MEMORY_PRESSURE` |
| Remediation approval | Automated tests plus distinct operator key and acknowledged submission observed locally |
| Successful recovery verification | Original job `43bb7735ed6448b784a3733ff0b4fa88` and replacement job `dd131865943840c6bb7f76e6acc093d1`; remediation ended `VERIFIED` |
| Shared memory root cause established | **Not proven.** A 1 GiB failure and a subsequent 2 GiB success support but do not isolate the hypothesis |
| Windows and Linux CI | Workflow configured for both operating systems; check individual Actions outcomes after the update |
| GPU job telemetry attribution | **Not established.** Samples capture whole device usage |
| Performance or accuracy optimization | **Not established.** No controlled evidence of improved throughput or equivalence |
| Reproducible model and dataset digests | **Not yet implemented** |
| External researcher or real TurtleBot validation adoption | **Not yet demonstrated** |
| Production multi tenant deployment | **Out of scope** |

## Evidence for the observed incident

The machine ran YOLO validation with `imgsz=960` and `batch=32`. Under a separate, bounded GPU memory reservation, the workload failed with a PyTorch DataLoader bus error. The supervisor recorded an incident, and an approved candidate changed `workers` to zero. The replacement succeeded and the remediation ledger accepted its metrics and attempt artifacts. See the [full incident case study](case_studies/shared_memory_recovery.md).

This is evidence of workflow execution and auditable recovery, not an isolated comparison of the two proposed mitigations or a benchmark on independent validation data. No private logs, weight files, or model datasets are distributed by this repository.

## Release and pilot gates

Before claiming readiness for a broader laboratory pilot, rerun the documented tests on the target machine, pin model and dataset provenance, conduct a backup and restore drill, capture container and CUDA environment metadata, and run controlled repeated failure and recovery trials. For model quality claims, evaluate on a held out, representative robotics data split with a reference Ultralytics run. Obtain real collaborator feedback and document operational incidents separately from deliberate injection experiments.

See [pilot protocol](pilot_protocol.md), [architecture](architecture.md), and [security boundaries](../SECURITY.md).
