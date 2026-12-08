# Release 0.1 acceptance gates

These are engineering acceptance tests, not claims of production readiness.

| Requirement | Evidence or gate |
| --- | --- |
| Unauthorized job submission denied | `tests/test_api.py` |
| Durable job status and result | `tests/test_queue.py`, `tests/test_worker.py` |
| Atomically claimed job | `tests/test_queue.py` |
| Worker crash lease reclamation | `tests/test_queue.py` |
| Invalid dataset inputs reported | `tests/test_evaluation.py` |
| Client cannot choose arbitrary file or command | `tests/test_api.py` |
| Separate API and worker processes | `python -m robotics_ai_ops.demo` |
| Real robot camera dataset audit | Not yet run on user data |
| Real GPU Ultralytics validation | Not yet run on user GPU |
| External researcher can use the service | Not yet established |
| Recover from kill during actual model validation | Not yet tested, lease unit tests only |
| Reproducible model and dataset hashes | Not yet implemented |
| GPU job telemetry attribution | Not yet established, device level samples only |

## Field validation protocol

1. Collect and verify ownership of a small real TurtleBot labeled validation set.
2. Register a local model and dataset, record a fixed dataset split and model file digest.
3. Submit an evaluation from another terminal or collaborator using the HTTP API.
4. Compare the returned mAP with the trusted CLI run using identical settings.
5. Kill a worker during a running job; check lease expiry and successful recovery without duplicate final commits.
6. Restart both services and verify that history, results and audit events remain accessible.
7. Record issue reports, review notes and operating logs before claiming practical adoption.
