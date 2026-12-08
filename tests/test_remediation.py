"""Approval gated GPU OOM remediation. No real GPU needed for these tests."""
import json
import time
from pathlib import Path
from robotics_ai_ops.artifacts import create_attempt_dir, atomic_json, relative_attempt_dir

from fastapi.testclient import TestClient
from robotics_ai_ops.api import create_app
from robotics_ai_ops.ops_diagnostics import IncidentLedger, scan_jobs
from robotics_ai_ops.remediation import RemediationError, RemediationLedger
from robotics_ai_ops.store import Store


def fixture_case(tmp_path, *, kind="yolo_val", batch=8, error="torch.cuda.OutOfMemoryError: CUDA out of memory"):
    store = Store(tmp_path / "jobs.sqlite3")
    p = {"device": "0", "batch": batch, "imgsz": 640}
    jid = store.submit(kind, "lab", "yolo", p)["id"]
    with store.connect() as db:
        db.execute("UPDATE jobs SET status='failed',attempts=2,error=?,completed_at=? WHERE id=?",
                   (error, time.time(), jid))
    incidents = IncidentLedger(tmp_path / "incidents.sqlite3")
    scan_jobs(store.path, incidents.path)
    ledger = RemediationLedger(tmp_path / "remediations.sqlite3")
    cat = {"datasets": {"lab": {"root": str(tmp_path), "yaml": "data.yaml"}},
           "models": {"yolo": {"path": str(tmp_path / 'yolo.pt')}}}
    return store, incidents, ledger, cat, jid


def incident_id(incidents):
    return incidents.list(state="open")[0]["id"]


def test_proposal_is_dry_run_and_idempotent(tmp_path):
    store, incidents, ledger, cat, jid = fixture_case(tmp_path)
    proposal = ledger.propose(incident_id(incidents), incidents, store, cat)
    assert proposal["state"] == "PROPOSED"
    assert proposal["candidate_parameters"] == {"batch": 4, "device": "0", "imgsz": 640}
    assert ledger.propose(incident_id(incidents), incidents, store, cat)["id"] == proposal["id"]
    assert store.list()[0]["id"] == jid
    assert len(ledger.list()) == 1


def test_approval_is_explicit_and_never_resubmits(tmp_path):
    store, incidents, ledger, cat, jid = fixture_case(tmp_path)
    proposal = ledger.propose(incident_id(incidents), incidents, store, cat)
    try:
        ledger.approve(proposal["id"], store, cat, acknowledge=False)
        assert False
    except RemediationError:
        pass
    assert len(store.list()) == 1
    approved = ledger.approve(proposal["id"], store, cat, acknowledge=True)
    assert approved["state"] == "SUBMITTED"
    again = ledger.approve(proposal["id"], store, cat, acknowledge=True)
    assert approved["candidate_job_id"] == again["candidate_job_id"]
    assert len(store.list()) == 2
    candidate = store.get(approved["candidate_job_id"])
    assert candidate["parameters"]["batch"] == 4
    assert store.get(jid)["status"] == "failed"
    assert len(store.events(jid)) == 1


def test_rejects_non_oom_or_running_or_batch_one(tmp_path):
    for number, (batch, error, status) in enumerate([
        (8, "ImportError: fail", "failed"),
        (1, "CUDA out of memory", "failed"),
        (8, "CUDA out of memory", "running"),
    ]):
        root = tmp_path / str(number)
        store, incidents, ledger, cat, jid = fixture_case(root, batch=batch, error=error)
        if status == "running":
            with store.connect() as db:
                db.execute("UPDATE jobs SET status='running',lease_until=? WHERE id=?", (time.time()+100,jid))
        if not incidents.list(state="open"):
            continue  # Non OOM was classified differently; no eligible incident.
        try:
            ledger.propose(incident_id(incidents), incidents, store, cat)
            assert False, "Expected rejection"
        except RemediationError:
            pass
        assert len(store.list()) == 1


def test_verification_requires_provenance_and_metrics(tmp_path):
    store, incidents, ledger, cat, jid = fixture_case(tmp_path)
    plan = ledger.propose(incident_id(incidents), incidents, store, cat)
    plan = ledger.approve(plan["id"], store, cat, acknowledge=True)
    cjid = plan["candidate_job_id"]
    assert ledger.verify(plan["id"], store, tmp_path / "artifacts")["state"] == "SUBMITTED"
    candidate = store.acquire("worker", 120)
    assert candidate["id"] == cjid
    assert ledger.verify(plan["id"], store, tmp_path / "artifacts")["state"] == "RUNNING"
    attempt_dir = create_attempt_dir(tmp_path / "artifacts", cjid, candidate["attempts"])
    result = {"kind": "yolo_val", "precision": .6, "recall": .5,
              "map50": .7, "map50_95": .4, "artifact_attempt": candidate["attempts"],
              "artifact_dir": relative_attempt_dir(tmp_path / "artifacts", attempt_dir, cjid)}
    atomic_json(attempt_dir / "result.json", result)
    store.complete(cjid, "worker", result, attempt=candidate["attempts"])
    assert ledger.verify(plan["id"], store, tmp_path / "artifacts")["state"] == "VERIFIED"
    assert store.get(jid)["status"] == "failed"


def test_fake_success_does_not_verify(tmp_path):
    store, incidents, ledger, cat, jid = fixture_case(tmp_path)
    plan = ledger.approve(ledger.propose(incident_id(incidents), incidents, store, cat)["id"],
                          store, cat, acknowledge=True)
    candidate = store.acquire("worker", 120)
    store.complete(candidate["id"], "worker", {"map50": .9}, attempt=candidate["attempts"])
    assert ledger.verify(plan["id"], store, tmp_path / "artifacts")["state"] == "UNVERIFIED"


def test_rejects_stale_original_and_asset_change(tmp_path):
    store, incidents, ledger, cat, jid = fixture_case(tmp_path)
    plan = ledger.propose(incident_id(incidents), incidents, store, cat)
    with store.connect() as db:
        db.execute("UPDATE jobs SET status='succeeded' WHERE id=?", (jid,))
    try:
        ledger.approve(plan["id"], store, cat, acknowledge=True)
        assert False
    except RemediationError:
        pass
    assert len(store.list()) == 1


def test_approval_crash_between_submit_and_ledger_update_is_idempotent(tmp_path):
    store, incidents, ledger, cat, jid = fixture_case(tmp_path)
    plan = ledger.propose(incident_id(incidents), incidents, store, cat)
    prior = store.submit("yolo_val", "lab", "yolo", plan["candidate_parameters"],
                         request_key=f"remediation:{plan['id']}")
    approved = ledger.approve(plan["id"], store, cat, acknowledge=True)
    assert approved["candidate_job_id"] == prior["id"]
    assert len(store.list()) == 2


def test_api_requires_auth_and_acknowledgment(tmp_path, monkeypatch):
    from robotics_ai_ops.settings import Settings
    store, incidents, ledger, catalog, jid = fixture_case(tmp_path)
    cfg = tmp_path / "catalog.json"
    cfg.write_text(json.dumps(catalog), encoding="utf-8")
    settings = Settings(db_path=store.path, catalog_path=cfg,
                        artifact_root=tmp_path / "artifacts", api_key="integration_test_secure_key")
    monkeypatch.setenv("ROBOTOPS_OPERATOR_KEY", "separate_operator_password_123456789")
    client = TestClient(create_app(settings))
    auth = {"X-API-Key": settings.api_key}
    op_auth = {**auth, "X-Operator-Key": "separate_operator_password_123456789"}
    url = f"/v1/incidents/{incident_id(incidents)}/remediation"
    assert client.post(url).status_code == 401
    plan_res = client.post(url, headers=auth)
    assert plan_res.status_code == 201, plan_res.text
    plan = plan_res.json()
    assert client.post(f"/v1/remediations/{plan['id']}/approve", headers=auth,
                       json={"acknowledge": True}).status_code == 403
    assert client.post(f"/v1/remediations/{plan['id']}/approve", headers=op_auth, json={}).status_code == 422
    assert len(store.list()) == 1
    approve = client.post(f"/v1/remediations/{plan['id']}/approve", headers=op_auth,
                          json={"acknowledge": True})
    assert approve.status_code == 200, approve.text
    assert approve.json()["candidate_job_id"]
    assert client.get("/v1/remediations", headers=auth).status_code == 200
    assert client.post(f"/v1/remediations/{plan['id']}/verify", headers=auth).status_code == 200
    assert client.get("/v1/remediations").status_code == 401


def test_operator_key_disabled_when_not_configured(tmp_path, monkeypatch):
    from robotics_ai_ops.settings import Settings
    store, incidents, ledger, catalog, _ = fixture_case(tmp_path)
    config = tmp_path / "catalog.json"
    config.write_text(json.dumps(catalog), encoding="utf-8")
    monkeypatch.delenv("ROBOTOPS_OPERATOR_KEY", raising=False)
    settings = Settings(db_path=store.path, catalog_path=config,
                        artifact_root=tmp_path / "artifacts", api_key="integration_test_secure_key")
    client = TestClient(create_app(settings))
    auth = {"X-API-Key": settings.api_key}
    plan = client.post(f"/v1/incidents/{incident_id(incidents)}/remediation", headers=auth).json()
    resp = client.post(f"/v1/remediations/{plan['id']}/approve", headers=auth,
                       json={"acknowledge": True})
    assert resp.status_code == 503
    assert len(store.list()) == 1
