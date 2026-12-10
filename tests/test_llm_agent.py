"""LLM is advisory only. These tests run without Ollama or CUDA."""
import json
import time
from urllib.error import URLError
import pytest
from fastapi.testclient import TestClient
from robotics_ai_ops.api import create_app
from robotics_ai_ops.llm_agent import (InvestigationLedger, InvestigationError,
    investigate, infer_ollama)
from robotics_ai_ops.ops_diagnostics import IncidentLedger, scan_jobs
from robotics_ai_ops.remediation import RemediationLedger
from robotics_ai_ops.settings import Settings
from robotics_ai_ops.store import Store


def incident_fixture(tmp_path, error="RuntimeError: DataLoader worker (pid 223) is killed by signal: Bus error. It is possible that dataloader's workers are out of shared memory."):
    store=Store(tmp_path/"jobs.sqlite3")
    job=store.submit("yolo_val","lab","yolo",{"batch":32,"imgsz":960,"device":"0"})
    with store.connect() as db:
        db.execute("UPDATE jobs SET status='failed',attempts=1,error=?,completed_at=? WHERE id=?",
                   (error,time.time(),job["id"]))
    incidents=IncidentLedger(tmp_path/"incidents.sqlite3")
    scan_jobs(store.path,incidents.path)
    iid=incidents.list(state="open")[0]["id"]
    remediations=RemediationLedger(tmp_path/"remediations.sqlite3")
    investigations=InvestigationLedger(incidents.path)
    catalog={"datasets":{"lab":{"root":str(tmp_path),"yaml":"data.yaml"}},
             "models":{"yolo":{"path":str(tmp_path/"yolo.pt")}}}
    return store,incidents,remediations,investigations,catalog,iid


def fake_result(action):
    return {"suspected_cause":"Likely DataLoader shared memory pressure",
            "evidence":"Recorded DataLoader bus error",
            "recommended_action":action,
            "rationale":"Try a separate candidate after operator review"}


def call_fixture(tmp_path,action):
    store,incidents,remediations,ledger,catalog,iid=incident_fixture(tmp_path)
    report=investigate(incident_id=iid,incidents=incidents,store=store,
         remediations=remediations,catalog=catalog,ledger=ledger,model="test-local",
         infer=lambda *a,**kw:fake_result(action))
    return report,store,remediations,ledger,iid


def test_eligible_llm_proposes_without_running(tmp_path):
    report,store,plans,ledger,iid=call_fixture(tmp_path,"workers_zero")
    assert report["disposition"]=="PROPOSED_AWAITING_OPERATOR"
    assert plans.get(report["plan_id"])["candidate_parameters"]["workers"]==0
    assert plans.get(report["plan_id"])["state"]=="PROPOSED"
    assert len(store.list())==1
    assert len(ledger.list(iid))==1


def test_llm_wrong_fix_is_rejected(tmp_path):
    report,store,plans,_,_=call_fixture(tmp_path,"halve_batch")
    assert report["disposition"]=="REJECTED_POLICY_MISMATCH"
    assert report["plan_id"] is None
    assert plans.list()==[]
    assert len(store.list())==1


def test_llm_can_ask_for_more_evidence(tmp_path):
    report,store,plans,_,_=call_fixture(tmp_path,"investigate_only")
    assert report["disposition"]=="NO_ACTION"
    assert plans.list()==[]
    assert len(store.list())==1


def test_rejects_unexpected_instructions_or_fields(tmp_path):
    store,incidents,plans,ledger,cat,iid=incident_fixture(tmp_path)
    with pytest.raises(InvestigationError,match="unexpected fields"):
        investigate(incident_id=iid,incidents=incidents,store=store,
            remediations=plans,catalog=cat,ledger=ledger,model="test-local",
            infer=lambda *a,**k:{**fake_result("workers_zero"),"command":"rm -rf /"})
    assert plans.list()==[]


def test_rejects_non_local_llm_endpoint():
    with pytest.raises(InvestigationError,match="local endpoint"):
        infer_ollama({},url="https://third-party.example",model="test")


def test_api_requires_auth_and_local_model(tmp_path,monkeypatch):
    store,incidents,plans,ledger,catalog,iid=incident_fixture(tmp_path)
    cfg=tmp_path/"catalog.json";cfg.write_text(json.dumps(catalog))
    settings=Settings(db_path=store.path,catalog_path=cfg,
        artifact_root=tmp_path/"artifacts",api_key="test_credential_of_sufficient_length")
    client=TestClient(create_app(settings))
    endpoint=f"/v1/incidents/{iid}/investigate"
    assert client.post(endpoint).status_code==401
    auth={"X-API-Key":settings.api_key}
    assert client.post(endpoint,headers=auth).status_code==503
    monkeypatch.setenv("ROBOTOPS_LLM_MODEL","local-test")
    monkeypatch.setattr("robotics_ai_ops.llm_agent.infer_ollama",lambda *args,**kwargs:fake_result("workers_zero"))
    result=client.post(endpoint,headers=auth)
    assert result.status_code==200,result.text
    assert result.json()["disposition"]=="PROPOSED_AWAITING_OPERATOR"
    assert store.list()[0]["status"]=="failed"
    history=client.get(f"/v1/incidents/{iid}/investigations",headers=auth)
    assert history.status_code==200
    assert history.json()["investigations"][0]["plan_id"]

def test_existing_verified_plan_not_marked_awaiting_approval(tmp_path):
    store,incidents,plans,ledger,cat,iid=incident_fixture(tmp_path)
    plan=plans.propose(iid,incidents,store,cat)
    # Distinct instance used to simulate previously persisted verified outcome.
    with plans.connect() as db:
        db.execute("UPDATE remediation_plans SET state='VERIFIED' WHERE id=?",(plan['id'],))
    report=investigate(incident_id=iid,incidents=incidents,store=store,
         remediations=plans,catalog=cat,ledger=ledger,model="test-local",
         infer=lambda *a,**kw:fake_result("workers_zero"))
    assert report["disposition"]=="EXISTING_PLAN_VERIFIED"
    assert len(store.list())==1
