import sqlite3
import time

from robotics_ai_ops.ops_diagnostics import classify, scan_jobs, IncidentLedger
from robotics_ai_ops.store import Store


def job(status="failed", err="", attempts=1, **rest):
    return {"id":"jobABC", "status":status,"error":err,"attempts":attempts,
            "created_at":100.0,"lease_until":rest.get("lease_until", 300.0)}


def test_oom_recognition_without_automatic_action():
    f = classify(job(err="torch.cuda.OutOfMemoryError: CUDA out of memory"), 150)
    assert f.code == "GPU_MEMORY_EXHAUSTED"
    assert f.severity == "critical"
    assert "approval" in f.action


def test_runtime_unavailable():
    f = classify(job(err="RuntimeError: No CUDA GPUs are available"), 150)
    assert f.code == "GPU_RUNTIME_UNAVAILABLE"


def test_dependency_failure():
    assert classify(job(err="ModuleNotFoundError: No module named 'yaml'"), 150).code == "DEPENDENCY_FAILURE"


def test_dataset_failure():
    assert classify(job(err="FileNotFoundError: dataset not found"), 150).code == "DATASET_FAILURE"


def test_expired_worker_lease_and_active_worker():
    assert classify(job(status="running", lease_until=105.0), 120).code == "EXPIRED_WORKER_LEASE"
    assert classify(job(status="running", lease_until=130.0), 120) is None


def test_queued_over_threshold_only():
    assert classify(job(status="queued"), 250, queue_limit_s=300) is None
    assert classify(job(status="queued"), 500, queue_limit_s=300).code == "QUEUE_WAIT_EXCEEDED"


def test_recovered_job_is_informational_and_resolved():
    f = classify(job(status="succeeded", attempts=2), 500)
    assert f.code == "RECOVERED_AFTER_RETRY"
    assert f.active is False
    assert classify(job(status="succeeded", attempts=1), 500) is None


def test_unknown_error_does_not_invent_diagnosis():
    assert classify(job(err="unrecognized weird failure"), 150).code == "UNCLASSIFIED_FAILURE"


def test_sensitive_text_redaction():
    f = classify(job(err="something happened token=verysecret password:abc123"), 150)
    assert "verysecret" not in f.evidence
    assert "abc123" not in f.evidence


def test_incident_persists_idempotently_and_resolves(tmp_path):
    store = Store(tmp_path/"jobs.sqlite3")
    submitted = store.submit("dataset_audit", "lab")
    jid = submitted["id"]
    with store.connect() as db:
        db.execute("UPDATE jobs SET status='failed', attempts=1, error='CUDA out of memory' WHERE id=?", (jid,))
    target = tmp_path/"incidents.sqlite3"
    a = scan_jobs(store.path, target, now=time.time())
    b = scan_jobs(store.path, target, now=time.time()+2)
    assert a["findings"] == b["findings"] == 1
    ledger = IncidentLedger(target)
    rows = ledger.list()
    assert len(rows) == 1 and rows[0]["state"] == "open"
    first_id = rows[0]["id"]
    with store.connect() as db:
        db.execute("UPDATE jobs SET status='succeeded', attempts=1, error=NULL WHERE id=?", (jid,))
    scan_jobs(store.path, target, now=time.time()+4)
    assert ledger.get(first_id)["state"] == "resolved"
    assert store.get(jid)["status"] == "succeeded"
    assert len(store.events(jid)) == 1


def test_recovered_event_does_not_mask_old_incident(tmp_path):
    store = Store(tmp_path/"jobs.sqlite3")
    jid = store.submit("dataset_audit", "lab")["id"]
    with store.connect() as db:
        db.execute("UPDATE jobs SET status='running', attempts=1, lease_until=1 WHERE id=?", (jid,))
    target=tmp_path/"incidents.sqlite3"
    scan_jobs(store.path, target, now=20)
    assert IncidentLedger(target).list(state="open")[0]["code"] == "EXPIRED_WORKER_LEASE"
    with store.connect() as db:
        db.execute("UPDATE jobs SET status='succeeded', attempts=2, lease_until=NULL WHERE id=?", (jid,))
    scan_jobs(store.path,target,now=30)
    items=IncidentLedger(target).list()
    assert {x["code"] for x in items} == {"EXPIRED_WORKER_LEASE", "RECOVERED_AFTER_RETRY"}
    assert all(x["state"] == "resolved" for x in items)


def test_no_db_no_silent_creation(tmp_path):
    missing = tmp_path/"missing.sqlite3"
    try:
        scan_jobs(missing, tmp_path/"incidents.sqlite3", now=1)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Expected FileNotFoundError")
    assert not missing.exists()


def test_api_incident_endpoints_protected(client, auth, sandbox):
    from robotics_ai_ops.ops_diagnostics import scan_jobs
    import time
    store = Store(sandbox[0].db_path)
    jid = store.submit("dataset_audit", "lab")["id"]
    with store.connect() as db:
        db.execute("UPDATE jobs SET status='failed', attempts=2, error='CUDA out of memory' WHERE id=?", (jid,))
    scan_jobs(store.path, store.path.with_name("incidents.sqlite3"), now=time.time())
    assert client.get("/v1/incidents").status_code == 401
    resp = client.get("/v1/incidents?state=open", headers=auth)
    assert resp.status_code == 200
    incident = resp.json()["incidents"][0]
    assert incident["job_id"] == jid
    assert client.get("/v1/incidents/"+incident["id"],headers=auth).status_code == 200
    assert client.get("/v1/incidents/unknown",headers=auth).status_code == 404
    assert client.get("/v1/incidents?state=unknown",headers=auth).status_code == 422
