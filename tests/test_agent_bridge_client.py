"""Bridge client and incident policy selection tests (no Ollama/network/GPU)."""
import json
import time
import pytest
from robotics_ai_ops.agent_bridge_client import BridgeError, infer_gpu_agent_bridge
from robotics_ai_ops.llm_agent import investigate
from robotics_ai_ops.ops_diagnostics import IncidentLedger, scan_jobs
from robotics_ai_ops.remediation import RemediationLedger
from robotics_ai_ops.llm_agent import InvestigationLedger
from robotics_ai_ops.store import Store


def test_bridge_rejects_external_endpoint():
    with pytest.raises(BridgeError,match="local HTTP endpoint"):
        infer_gpu_agent_bridge({},url="https://example.com:8766",model="x",token="x"*32)


def test_bridge_rejects_missing_key():
    with pytest.raises(BridgeError,match="strong shared token"):
        infer_gpu_agent_bridge({},url="http://127.0.0.1:8766",model="x",token="short")


def test_bridge_posts_bounded_incident(monkeypatch):
    output={"recommended_action":"workers_zero","suspected_cause":"possible shared memory pressure",
            "evidence":"a bus error","rationale":"reduce data loading workers"}
    seen={}
    class Response:
        def __enter__(self): return self
        def __exit__(self,*args): return None
        def read(self,n): return json.dumps(output).encode()
    def stub(request,timeout):
        seen['url']=request.full_url
        seen['key']=request.get_header("X-agent-bridge-key")
        seen['body']=json.loads(request.data)
        return Response()
    monkeypatch.setattr("robotics_ai_ops.agent_bridge_client.urlopen",stub)
    got=infer_gpu_agent_bridge({"incident_code":"S"},url="http://host.docker.internal:8766",model="x",token="t"*32)
    assert got==output
    assert seen['url']=="http://host.docker.internal:8766/v1/investigate"
    assert seen['key']=="t"*32
    assert seen['body']['incident']=={"incident_code":"S"}


def test_existing_incident_uses_bridge_but_not_approval(tmp_path,monkeypatch):
    store=Store(tmp_path/"jobs.sqlite3")
    job=store.submit("yolo_val","lab","yolo",{"batch":32,"imgsz":960,"device":"0"})
    with store.connect() as db:
        db.execute("UPDATE jobs SET status='failed',attempts=1,error=?,completed_at=? WHERE id=?",
            ("RuntimeError: DataLoader worker (pid 223) is killed by signal: Bus error. Shared memory.",time.time(),job['id']))
    incidents=IncidentLedger(tmp_path/"incidents.sqlite3");scan_jobs(store.path,incidents.path)
    iid=incidents.list(state="open")[0]['id']
    plans=RemediationLedger(tmp_path/"plans.sqlite3");ledger=InvestigationLedger(incidents.path)
    calls=[]
    def fake_bridge(data,*,url,model,token):
        calls.append(data)
        return {"suspected_cause":"Likely shared memory pressure","evidence":"Recorded bus error",
                "recommended_action":"workers_zero","rationale":"Try workers zero with operator approval"}
    monkeypatch.setenv("ROBOTOPS_AGENT_BRIDGE_URL","http://host.docker.internal:8766")
    monkeypatch.setenv("ROBOTOPS_AGENT_BRIDGE_KEY","x"*32)
    monkeypatch.setattr("robotics_ai_ops.llm_agent.infer_gpu_agent_bridge",fake_bridge)
    report=investigate(incident_id=iid,incidents=incidents,store=store,
        remediations=plans,catalog={"datasets":{"lab":{}},"models":{"yolo":{}}},
        ledger=ledger,model="test-local")
    assert len(calls)==1 and calls[0]['incident_code']=="DATALOADER_SHARED_MEMORY_PRESSURE"
    assert report['disposition']=="PROPOSED_AWAITING_OPERATOR"
    assert plans.get(report['plan_id'])['state']=="PROPOSED"
    assert len(store.list())==1
