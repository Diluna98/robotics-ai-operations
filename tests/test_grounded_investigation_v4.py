import json
import sqlite3
import time

import pytest
from robotics_ai_ops.agentic_diagnostics import AgenticLedger, AgenticError
from robotics_ai_ops.grounded_investigation import investigate_grounded, retrieve_grounding
from robotics_ai_ops.remediation import RemediationLedger

JID = "a" * 32
IID = "d" * 24
PID = "b" * 24


class Incidents:
    def get(self, incident_id):
        if incident_id != IID:
            return None
        return {"id": IID, "job_id": JID, "code": "DATALOADER_SHARED_MEMORY_PRESSURE",
                "evidence": "DataLoader worker (pid 223) is killed by signal: Bus error.",
                "state": "open", "severity": "warning"}


class Store:
    def get(self, job_id):
        if job_id != JID:
            return None
        return {"id": JID, "kind": "yolo_val", "status": "failed", "attempts": 1,
                "error": "RuntimeError: DataLoader worker (pid 223) is killed by signal: Bus error.",
                "parameters": {"batch": 32, "device": "0", "imgsz": 960},
                "dataset_id": "coco128", "model_id": "yolo11n"}
    def events(self, job_id):
        return []
    def submit(self, *args, **kwargs):
        raise AssertionError("Investigation must not submit jobs")


def remediations(tmp_path, *, verified=True):
    ledger = RemediationLedger(tmp_path / "remediations.db")
    if verified:
        params = {"batch": 32, "device": "0", "imgsz": 960}
        replacement = {**params, "workers": 0}
        with ledger.connect() as db:
            db.execute("""INSERT INTO remediation_plans
                (id, incident_id, parent_job_id, candidate_job_id, state,
                 source_parameters_json, candidate_parameters_json, explanation,
                 verification_note, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (PID, IID, JID, "c" * 32, "VERIFIED", json.dumps(params),
                 json.dumps(replacement), "Reduce worker count", "Verified artifact", time.time(), time.time()))
            db.commit()
    return ledger


def response(bundle, *, model="model", experiments=None, checks=None, cited=None):
    assert bundle["job_id"] == JID
    experiments = experiments if experiments is not None else []
    checks = checks if checks is not None else []
    cited = cited or {"citation": f"job:{JID}#parameters.batch", "source": "incident_bundle", "value": 32}
    return {"summary": "The failure and recovery are recorded, not causal proof.",
      "hypotheses": [{"cause": "Possible shared memory issue", "support": "Worker bus error",
                      "uncertainty": "Historical shared memory telemetry not measured"}],
      "tool_trace": [{"tool": "get_incident_history", "source": "operations_record"}],
      "experiments": experiments, "decision": "propose_experiments" if experiments else "no_further_experiment",
      "grounding": {"verified_facts": [cited], "evidence_reference_count": 2,
                    "limitations": "Observations only"},
      "experiment_checks": checks}


def run(tmp_path, *, plan=True, infer=None):
    return investigate_grounded(incident_id=IID, incidents=Incidents(), store=Store(),
        remediations=remediations(tmp_path, verified=plan), catalog={},
        ledger=AgenticLedger(tmp_path / "investigations.db"),
        model="model", url="", token="", infer=infer or response)


def test_verified_recovery_no_more_experiment_and_persistent_grounding(tmp_path):
    result = run(tmp_path, infer=lambda b, *, model: response(b, model=model,
        cited={"citation": f"plan:{PID}#state", "value": "VERIFIED", "source": "incident_bundle"}))
    assert result["disposition"] == "EXISTING_PLAN_VERIFIED"
    assert result["experiments"] == []
    stored = retrieve_grounding(AgenticLedger(tmp_path / "investigations.db"), result["id"])
    assert stored["grounding"]["verified_facts"][0]["value"] == "VERIFIED"
    assert stored["decision"] == "no_further_experiment"


def test_invalid_batch_cannot_enter_approval_queue(tmp_path):
    exp = {"kind": "batch", "value": 64, "rationale": "Try a different batch",
           "success_criterion": "No bus error"}
    check = {"kind": "batch", "value": 64, "status": "ELIGIBLE_FOR_POLICY_REVIEW", "reason": "Suggested"}
    result = run(tmp_path, plan=False, infer=lambda b, *, model: response(b,
        experiments=[exp], checks=[check]))
    assert result["experiments"] == []
    assert result["experiment_checks"][0]["status"] == "REJECTED_PARAMETER"


def test_existing_plan_blocks_even_a_valid_looking_trial(tmp_path):
    exp = {"kind": "batch", "value": 16, "rationale": "Compare resource use",
           "success_criterion": "No bus error"}
    check = {"kind": "batch", "value": 16, "status": "ELIGIBLE_FOR_POLICY_REVIEW", "reason": "Suggested"}
    result = run(tmp_path, infer=lambda b, *, model: response(b,
        experiments=[exp], checks=[check]))
    assert result["disposition"] == "EXISTING_PLAN_VERIFIED"
    assert result["experiments"] == []
    assert result["experiment_checks"][0]["status"] == "EXISTING_REMEDIATION"


def test_rejects_forged_evidence_value(tmp_path):
    with pytest.raises(AgenticError, match="Evidence value"):
        run(tmp_path, infer=lambda b, *, model: response(b, cited={
            "citation": f"job:{JID}#parameters.batch", "value": 16, "source": "incident_bundle"}))


def test_new_supported_trial_awaits_operator_instead_of_executing(tmp_path):
    exp = {"kind": "batch", "value": 16, "rationale": "Lower memory demand",
           "success_criterion": "No bus error"}
    check = {"kind": "batch", "value": 16, "status": "ELIGIBLE_FOR_POLICY_REVIEW", "reason": "One parameter"}
    result = run(tmp_path, plan=False, infer=lambda b, *, model: response(b,
        experiments=[exp], checks=[check]))
    assert result["disposition"] == "ADVISORY"
    assert len(result["experiments"]) == 1
    assert result["experiments"][0]["state"] == "AWAITING_OPERATOR"
    assert result["experiments"][0]["candidate_job_id"] is None
