"""CPU-only regression tests for evidence seeking, approval and idempotency."""
import json
import time
import pytest
from fastapi.testclient import TestClient
from robotics_ai_ops.agentic_diagnostics import (
    AgenticLedger, AgenticError, investigate_agentic)
from robotics_ai_ops.api import create_app
from robotics_ai_ops.ops_diagnostics import IncidentLedger, scan_jobs
from robotics_ai_ops.remediation import RemediationLedger
from robotics_ai_ops.settings import Settings
from robotics_ai_ops.store import Store


def fixture(tmp_path):
    store=Store(tmp_path/"jobs.sqlite3")
    job=store.submit("yolo_val","lab","yolo",{"batch":32,"imgsz":960,"device":"0"})
    with store.connect() as db:
        db.execute("UPDATE jobs SET status='failed',attempts=1,error=?,completed_at=? WHERE id=?",
                   ("RuntimeError: DataLoader worker (pid 223) killed by signal: Bus error. "
                    "It is possible that dataloader workers are out of shared memory.",time.time(),job["id"]))
    incidents=IncidentLedger(tmp_path/"incidents.sqlite3")
    scan_jobs(store.path,incidents.path)
    iid=incidents.list(state="open")[0]["id"]
    remediations=RemediationLedger(tmp_path/"remediations.sqlite3")
    ledger=AgenticLedger(tmp_path/"agentic.sqlite3")
    catalog={"datasets":{"lab":{"root":str(tmp_path),"yaml":"data.yaml"}},
             "models":{"yolo":{"path":str(tmp_path/"yolo.pt")}}}
    return store,incidents,iid,remediations,ledger,catalog


def report():
    return {"summary":"Shared memory pressure is plausible; compare controlled alternatives.",
      "hypotheses":[{"cause":"DataLoader shared memory","support":"Bus error in worker",
                     "uncertainty":"No measured shm allocation at failure time"}],
      "experiments":[
        {"kind":"docker_shm","value":2048,"rationale":"Isolate container shm limit",
         "success_criterion":"Same workload succeeds and is reproducible"},
        {"kind":"workers","value":0,"rationale":"Remove DataLoader subprocesses",
         "success_criterion":"Valid metrics and matching committed artifact"},
        {"kind":"batch","value":16,"rationale":"Check batch related pressure",
         "success_criterion":"Job completes under comparable conditions"}],
      "tool_trace":[{"tool":"get_prior_remediation","source":"historical_record"}]}


def invoke(fx):
    store,incidents,iid,plans,ledger,catalog=fx
    return investigate_agentic(incident_id=iid,incidents=incidents,store=store,
        remediations=plans,catalog=catalog,ledger=ledger,model="test",url="http://localhost:8766",
        token="x"*32,infer=lambda bundle,**kw:report())


def test_agent_can_propose_multiple_experiments_without_incident_action_table(tmp_path):
    fx=fixture(tmp_path)
    result=invoke(fx)
    assert result["disposition"]=="ADVISORY"
    states={e["kind"]: e["state"] for e in result["experiments"]}
    assert states=={"docker_shm":"MANUAL_REVIEW_ONLY","workers":"AWAITING_OPERATOR","batch":"AWAITING_OPERATOR"}
    assert len(fx[0].list())==1
    assert result["tool_trace"][0]["source"]=="historical_record"


def test_verified_remediation_blocks_duplicate_execution(tmp_path):
    fx=fixture(tmp_path)
    store,incidents,iid,plans,ledger,catalog=fx
    p=plans.propose(iid,incidents,store,catalog)
    with plans.connect() as db:
        db.execute("UPDATE remediation_plans SET state='VERIFIED' WHERE id=?",(p["id"],))
    result=invoke(fx)
    assert result["disposition"]=="EXISTING_PLAN_VERIFIED"
    assert all(e["state"]=="EXISTING_REMEDIATION" for e in result["experiments"])
    with pytest.raises(AgenticError,match="not eligible"):
        ledger.approve(result["experiments"][1]["id"],store=store,incidents=incidents,
                       remediations=plans,catalog=catalog,acknowledge=True)
    assert len(store.list())==1


def test_operator_approval_and_single_candidate_idempotency(tmp_path):
    fx=fixture(tmp_path)
    store,incidents,iid,plans,ledger,catalog=fx
    result=invoke(fx)
    workers=next(x for x in result["experiments"] if x["kind"]=="workers")
    batch=next(x for x in result["experiments"] if x["kind"]=="batch")
    with pytest.raises(AgenticError,match="acknowledgement"):
        ledger.approve(workers["id"],store=store,incidents=incidents,remediations=plans,catalog=catalog,acknowledge=False)
    assert len(store.list())==1
    approved=ledger.approve(workers["id"],store=store,incidents=incidents,remediations=plans,catalog=catalog,acknowledge=True)
    assert approved["state"]=="SUBMITTED"
    candidate=store.get(approved["candidate_job_id"])
    assert candidate["parameters"]=={"batch":32,"imgsz":960,"device":"0","workers":0}
    assert len(store.list())==2
    repeated=ledger.approve(workers["id"],store=store,incidents=incidents,remediations=plans,catalog=catalog,acknowledge=True)
    assert repeated["candidate_job_id"]==approved["candidate_job_id"]
    with pytest.raises(AgenticError,match="already been submitted"):
        ledger.approve(batch["id"],store=store,incidents=incidents,remediations=plans,catalog=catalog,acknowledge=True)
    assert len(store.list())==2


def test_bounded_agent_output_rejects_embedded_command(tmp_path):
    fx=fixture(tmp_path)
    store,incidents,iid,plans,ledger,catalog=fx
    with pytest.raises(AgenticError,match="response format"):
        investigate_agentic(incident_id=iid,incidents=incidents,store=store,
            remediations=plans,catalog=catalog,ledger=ledger,model="test",url="http://localhost",
            token="x"*32,infer=lambda *args,**kwargs:{**report(),"shell":"echo hacked"})
    assert len(store.list())==1


def test_api_requires_operator_key_for_experiment_submission(tmp_path,monkeypatch):
    fx=fixture(tmp_path)
    store,incidents,iid,plans,ledger,catalog=fx
    # API uses a dedicated on-disk ledger beside the job DB.
    settings=Settings(db_path=store.path,catalog_path=tmp_path/"catalog.json",
       artifact_root=tmp_path/"artifacts",api_key="test_api_key_of_sufficient_length")
    (tmp_path/"catalog.json").write_text(json.dumps(catalog))
    monkeypatch.setenv("ROBOTOPS_LLM_MODEL","local-test")
    monkeypatch.setenv("ROBOTOPS_OPERATOR_KEY","separate_operator_key_of_sufficient_length")
    monkeypatch.setattr("robotics_ai_ops.agentic_diagnostics.infer_gpu_agent_bridge",
        lambda bundle,**kw:report())
    monkeypatch.setenv("ROBOTOPS_AGENT_BRIDGE_URL","http://host.docker.internal:8766")
    monkeypatch.setenv("ROBOTOPS_AGENT_BRIDGE_KEY","x"*32)
    client=TestClient(create_app(settings))
    target=f"/v1/incidents/{iid}/agentic-investigate"
    assert client.post(target).status_code==401
    auth={"X-API-Key":settings.api_key}
    r=client.post(target,headers=auth)
    assert r.status_code==200,r.text
    experiment=next(x for x in r.json()["experiments"] if x["kind"]=="workers")
    approve=f"/v1/agent-experiments/{experiment['id']}/approve"
    assert client.post(approve,headers=auth,json={"acknowledge":True}).status_code==403
    assert len(store.list())==1
    operator={**auth,"X-Operator-Key":"separate_operator_key_of_sufficient_length"}
    approved=client.post(approve,headers=operator,json={"acknowledge":True})
    assert approved.status_code==200,approved.text
    assert approved.json()["state"]=="SUBMITTED"
    assert len(store.list())==2


def test_verification_does_not_claim_success_without_artifacts(tmp_path):
    fx=fixture(tmp_path)
    store,incidents,iid,plans,ledger,catalog=fx
    result=invoke(fx)
    workers=next(x for x in result["experiments"] if x["kind"]=="workers")
    approved=ledger.approve(workers["id"],store=store,incidents=incidents,
                            remediations=plans,catalog=catalog,acknowledge=True)
    assert ledger.verify(workers["id"],store=store,artifact_root=tmp_path/"artifacts")["state"]=="SUBMITTED"
    with store.connect() as db:
        db.execute("UPDATE jobs SET status='succeeded',attempts=1,result_json=? WHERE id=?",
                   (json.dumps({"kind":"yolo_val","precision":0.6,"recall":0.7,
                       "map50":0.6,"map50_95":0.4,"workers_requested":0,
                       "artifact_attempt":1,"artifact_dir":"attempts/1"}),
                    approved["candidate_job_id"]))
    report=ledger.verify(workers["id"],store=store,artifact_root=tmp_path/"artifacts")
    assert report["state"]=="UNVERIFIED"
    assert "Missing or inconsistent" in report["verification_note"]
