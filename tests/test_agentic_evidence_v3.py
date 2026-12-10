from robotics_ai_ops.agentic_diagnostics import _bundle, _validate_report


def test_bundle_has_stable_incident_and_job_identifiers():
    incident = {"id": "b" * 24, "code": "DATALOADER_SHARED_MEMORY_PRESSURE", "evidence": "bus error"}
    job = {"id": "a" * 32, "kind": "yolo_val", "status": "failed",
           "attempts": 1, "parameters": {"batch": 32, "imgsz": 960, "device": "0"}}
    class Store:
        def events(self, job_id):
            return []
    bundle = _bundle(incident, job, Store(), {"id": "p" * 24, "state": "VERIFIED",
                                                   "candidate_parameters": {"workers": 0}})
    assert bundle["incident_id"] == incident["id"]
    assert bundle["job_id"] == job["id"]
    assert bundle["prior_remediation"]["state"] == "VERIFIED"


def test_accepts_evidence_provenance_and_no_redundant_experiments():
    report = {"summary": "A verified recovery exists; no further trial is required for now.",
        "hypotheses": [{"cause": "Possible shared memory issue", "support": "Worker bus error",
                        "uncertainty": "Original shared memory use not measured"}],
        "experiments": [], "tool_trace": [
            {"tool": "get_incident_history", "source": "operations_record"},
            {"tool": "search_mlflow_runs", "source": "mlflow_record"},
            {"tool": "compare_mlflow_runs", "source": "mlflow_record"}]}
    assert _validate_report(report) == report
