"""Deterministic claim audit and persistence regression tests, no Ollama or GPU."""
import json
import time

import pytest
from fastapi.testclient import TestClient

from robotics_ai_ops.causal_claim_audit import (
    audit_claim, compute_causal_audit, audit_existing_grounded_report,
    retrieve_causal_audit,
)
from robotics_ai_ops.agentic_diagnostics import AgenticLedger
from robotics_ai_ops.remediation import RemediationLedger
from robotics_ai_ops.grounded_investigation import _save_grounding

JID = "a" * 32
IID = "d" * 24
PID = "b" * 24
RUN_FAIL = "86dd653e7c714ef6b8b82342b2eb5f36"
RUN_SUCCESS = "4e65974be82149fb8e2629823f83fceb"


def job():
    return {"id": JID, "kind": "yolo_val", "status": "failed", "attempts": 1,
            "dataset_id": "coco128", "model_id": "yolo11n",
            "parameters": {"batch": 32, "device": "0", "imgsz": 960},
            "error": "RuntimeError: DataLoader worker (pid 223) is killed by signal: Bus error."}


def plan():
    return {"id": PID, "incident_id": IID, "state": "VERIFIED", "parent_job_id": JID,
            "candidate_job_id": "c" * 32,
            "source_parameters": job()["parameters"],
            "candidate_parameters": {**job()["parameters"], "workers": 0},
            "verification_note": "Metrics and artifact verified, not cause"}


def facts():
    return [
        {"citation": f"job:{JID}#parameters.batch", "value": 32, "source": "incident_bundle"},
        {"citation": f"run:{RUN_FAIL}#status", "value": "FAILED", "source": "mlflow"},
        {"citation": f"run:{RUN_SUCCESS}#params.request_batch", "value": "32", "source": "mlflow"},
        {"citation": f"run:{RUN_SUCCESS}#metrics.map50", "value": 0.645856, "source": "mlflow"},
        {"citation": f"plan:{PID}#state", "value": "VERIFIED", "source": "incident_bundle"},
    ]


def classify(text, p=None):
    return audit_claim(text, job=job(), plan=plan() if p is None else p,
                       verified_facts=facts(), label="test")


def test_original_bus_error_is_observed():
    result = classify("DataLoader worker experienced a Bus error.")
    assert result["classification"] == "observed"
    assert result["evidence_refs"]


def test_shared_memory_is_plausible_but_not_proven():
    result = classify("Shared memory pressure is likely following a DataLoader bus error.")
    assert result["classification"] == "supported_hypothesis"
    assert "unavailable" in result["reason"].lower()


def test_false_statement_no_prior_remediation_is_contradicted():
    result = classify("No prior remediation is recorded.")
    assert result["classification"] == "contradicted"
    assert result["code"] == "VERIFIED_REMEDIATION_EXISTS"


def test_unconditional_batch_capacity_claim_is_contradicted():
    result = classify("Batch size 32 at imgsz=960 exceeds shared memory capacity.")
    assert result["classification"] == "contradicted"
    assert result["code"] == "SUCCESSFUL_SAME_BATCH_CONFIGURATION"


def test_same_batch_without_verified_recovery_cannot_be_contradicted():
    result = audit_claim("Batch 32 exceeds memory capacity", job=job(), plan=None,
                         verified_facts=facts(), label="test")
    assert result["classification"] != "contradicted"


def test_gpu_vram_vs_shared_memory_is_not_causal_proof():
    result = classify("GPU memory usage at batch 32 leads to DataLoader failure.")
    assert result["classification"] == "insufficient_evidence"
    assert result["code"] == "VRAM_AND_SHARED_MEMORY_DISTINCT"


def test_falsely_reported_cuda_oom_exception_is_contradicted():
    result = classify("The failure was CUDA out of memory.")
    assert result["classification"] == "contradicted"
    assert result["code"] == "WRONG_RECORDED_EXCEPTION_TYPE"


def test_workercount_causal_effect_requires_comparison():
    result = classify("Worker count does not affect performance metrics at fixed batch.")
    assert result["classification"] == "unsupported_comparison"


def test_map50_drop_requires_comparable_baseline():
    result = classify(f"run:{RUN_SUCCESS} shows map50 dropping to 0.645856.")
    assert result["classification"] == "unsupported_comparison"
    assert result["evidence_refs"] == [f"run:{RUN_SUCCESS}#metrics.map50",
                                      f"run:{RUN_SUCCESS}#params.request_batch"]


def test_multi_assertion_cannot_be_mistaken_for_observed_batch_value():
    result = classify("Batch size 32 was observed, and it caused VRAM exhaustion.")
    assert result["classification"] != "observed"


def test_exact_batch_value_is_observed_without_causal_claim():
    result = classify("Recorded batch size is 32.")
    assert result["classification"] == "observed"


def test_exact_metric_claim_is_observed_but_not_an_effect():
    result = classify(f"Recorded mAP50 = 0.645856 in run:{RUN_SUCCESS}.")
    assert result["classification"] == "observed"


def test_unrecognized_causal_claim_cannot_be_auto_accepted():
    result = classify("The model lost accuracy because of hidden scheduler contention.")
    assert result["classification"] in {"insufficient_evidence", "unsupported_comparison"}


def test_full_report_audits_each_hypothesis_and_summary():
    report = {"id": "f" * 24,
              "summary": "Batch size 32 at imgsz=960 exceeds shared memory capacity.",
              "hypotheses": [
                  {"cause": "GPU memory usage at batch 32 leads to failure.",
                   "support": "mAP50 dropped to 0.645856.", "uncertainty": "Not measured"},
                  {"cause": "Shared memory pressure is likely.",
                   "support": "DataLoader worker Bus error.", "uncertainty": "No direct shm metrics"},
              ]}
    audit = compute_causal_audit(report, {"verified_facts": facts()}, job(), plan())
    assert audit["summary"]["total"] == 5
    assert audit["summary"]["needs_review"]
    assert [x["classification"] for x in audit["claims"]] == [
        "contradicted", "insufficient_evidence", "unsupported_comparison",
        "supported_hypothesis", "observed",
    ]


def test_no_llm_or_workload_is_called_in_reaudit(tmp_path):
    ledger = AgenticLedger(tmp_path / "agentic.db")
    class MockStore:
        def get(self, identifier):
            assert identifier == JID
            return job()
        def submit(self, *args, **kwargs):
            raise AssertionError("Audit must not submit jobs")
    recovery = RemediationLedger(tmp_path / "remediation.db")
    with recovery.connect() as db:
        db.execute("""INSERT INTO remediation_plans
            (id,incident_id,parent_job_id,candidate_job_id,state,
             source_parameters_json,candidate_parameters_json,explanation,
             verification_note,created_at,updated_at)
            VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            (PID, IID, JID, "c"*32, "VERIFIED", json.dumps(job()["parameters"]),
             json.dumps(plan()["candidate_parameters"]), "worker zero", "Artifact matched", time.time(), time.time()))
        db.commit()
    summary = "Failure at batch 32 due to GPU memory, degraded mAP50."
    report = ledger.save(IID, job(), "test-model", {
        "summary": summary,
        "hypotheses": [{"cause": "DataLoader shared memory pressure is likely",
                        "support": "DataLoader worker Bus error.",
                        "uncertainty": "No measured /dev/shm"}],
        "tool_trace": [], "experiments": []}, plan())
    _save_grounding(ledger, report["id"], "no_further_experiment",
                    {"verified_facts": facts(), "evidence_reference_count": 4,
                     "limitations": "Recorded values"}, [])
    first = audit_existing_grounded_report(report_id=report["id"], ledger=ledger,
                                           store=MockStore(), remediations=recovery)
    second = audit_existing_grounded_report(report_id=report["id"], ledger=ledger,
                                            store=MockStore(), remediations=recovery)
    persisted = retrieve_causal_audit(ledger, report["id"])
    assert first == second == persisted
    assert any(x["classification"] == "observed" for x in first["claims"])
    assert first["summary"]["needs_review"]
    with ledger.connect() as db:
        count = db.execute("SELECT COUNT(*) FROM agentic_causal_audits_v1").fetchone()[0]
    assert count == 1


def test_unknown_report_is_rejected_without_database_mutations(tmp_path):
    ledger = AgenticLedger(tmp_path / "empty.db")
    with pytest.raises(ValueError, match="Grounded report not found"):
        audit_existing_grounded_report(report_id="f"*24, ledger=ledger,
                                       store=object(), remediations=object())


def test_unauthorized_audit_route_is_protected(tmp_path, monkeypatch):
    from robotics_ai_ops.api import create_app
    from robotics_ai_ops.settings import Settings
    # Keep isolated from user settings and actual operator credentials.
    settings = Settings(api_key="x"*24, db_path=tmp_path/"jobs.db",
                        catalog_path=tmp_path/"catalog.json", artifact_root=tmp_path/"artifacts")
    (tmp_path/"catalog.json").write_text(json.dumps({"datasets": {}, "models": {}}))
    app = create_app(settings)
    client = TestClient(app)
    res = client.post("/v1/agentic-grounding/" + "f"*24 + "/audit")
    assert res.status_code == 401
    res = client.get("/v1/agentic-claim-audit/" + "f"*24)
    assert res.status_code == 401
