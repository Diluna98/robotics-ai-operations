"""Regression tests for the observed Dec 2026 DataLoader bus error.

These tests only use temporary SQLite files and a mocked YOLO interface.
They do not allocate GPU memory, change Docker, or submit network jobs.
"""
from __future__ import annotations

import json
import sys
import time
import types

import pytest
from fastapi.testclient import TestClient

from robotics_ai_ops.api import create_app
from robotics_ai_ops.artifacts import atomic_json, create_attempt_dir, relative_attempt_dir
from robotics_ai_ops.evaluation import yolo_validate
from robotics_ai_ops.ops_diagnostics import IncidentLedger, classify, scan_jobs
from robotics_ai_ops.remediation import RemediationError, RemediationLedger
from robotics_ai_ops.settings import Settings
from robotics_ai_ops.store import Store


BUS_ERROR = ("RuntimeError: DataLoader worker (pid 223) is killed by signal: "
             "Bus error. It is possible that dataloader's workers are out of "
             "shared memory. Please try to raise your shared memory limit.")


def make_failed_job(tmp_path, *, workers=None, error=BUS_ERROR):
    store = Store(tmp_path / "jobs.sqlite3")
    p = {"imgsz": 960, "batch": 32, "device": "0"}
    if workers is not None:
        p["workers"] = workers
    jid = store.submit("yolo_val", "coco128", "yolo11n", p)["id"]
    with store.connect() as db:
        db.execute("UPDATE jobs SET status='failed',attempts=1,error=?,completed_at=? WHERE id=?",
                   (error, time.time(), jid))
    incidents = IncidentLedger(tmp_path / "incidents.sqlite3")
    scan_jobs(store.path, incidents.path)
    ledger = RemediationLedger(tmp_path / "remediations.sqlite3")
    catalog = {"datasets": {"coco128": {"root": str(tmp_path), "yaml": "data.yaml"}},
               "models": {"yolo11n": {"path": str(tmp_path / "yolo11n.pt")}}}
    return store, incidents, ledger, catalog, jid


def test_real_dataloader_bus_error_classified_as_suspected_shm():
    finding = classify({"id": "example", "status": "failed", "attempts": 1,
                        "error": BUS_ERROR}, time.time())
    assert finding.code == "DATALOADER_SHARED_MEMORY_PRESSURE"
    assert finding.severity == "warning"
    assert "not a verified root cause" in finding.explanation
    assert "workers=0" in finding.action
    assert "GPU_MEMORY_EXHAUSTED" != finding.code


def test_unrelated_bus_error_and_cuda_oom_not_conflated():
    base = {"id": "example", "status": "failed", "attempts": 1}
    assert classify({**base, "error": "RuntimeError: generic Bus error"}, time.time()).code == "UNCLASSIFIED_FAILURE"
    assert classify({**base, "error": "torch.cuda.OutOfMemoryError: CUDA out of memory"}, time.time()).code == "GPU_MEMORY_EXHAUSTED"


def test_historical_incident_rescan_resolves_old_unclassified(tmp_path):
    store, incidents, _, _, jid = make_failed_job(tmp_path)
    # Simulate the old classifier which assigned this exact job an unknown code.
    old_id = "old-unclassified-record"
    with incidents.connect() as db:
        db.execute("""INSERT INTO incidents VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                   (old_id, jid, "UNCLASSIFIED_FAILURE", "warning", "open", 1, 1, None,
                    "Old diagnosis", "Inspect", "Bus error", 1))
    scan_jobs(store.path, incidents.path)
    rows = incidents.list()
    assert len(rows) == 2
    assert incidents.get(old_id)["state"] == "resolved"
    assert [r["code"] for r in incidents.list(state="open")] == ["DATALOADER_SHARED_MEMORY_PRESSURE"]
    scan_jobs(store.path, incidents.path)
    assert len(incidents.list()) == 2


def test_shm_plan_is_dry_run_and_only_changes_workers(tmp_path):
    store, incidents, ledger, catalog, jid = make_failed_job(tmp_path)
    iid = incidents.list(state="open")[0]["id"]
    plan = ledger.propose(iid, incidents, store, catalog)
    assert plan["candidate_parameters"] == {"imgsz": 960, "batch": 32, "device": "0", "workers": 0}
    assert "shared-memory" in plan["explanation"]
    assert ledger.propose(iid, incidents, store, catalog)["id"] == plan["id"]
    assert len(store.list()) == 1
    assert store.get(jid)["status"] == "failed"
    assert len(ledger.list()) == 1


def test_shm_mitigation_rejects_already_zero_workers(tmp_path):
    store, incidents, ledger, catalog, _ = make_failed_job(tmp_path, workers=0)
    with pytest.raises(RemediationError, match="already used workers=0"):
        ledger.propose(incidents.list(state="open")[0]["id"], incidents, store, catalog)


def test_explicit_approval_and_idempotency(tmp_path):
    store, incidents, ledger, catalog, jid = make_failed_job(tmp_path)
    plan = ledger.propose(incidents.list(state="open")[0]["id"], incidents, store, catalog)
    with pytest.raises(RemediationError, match="acknowledgement"):
        ledger.approve(plan["id"], store, catalog, acknowledge=False)
    assert len(store.list()) == 1
    approved = ledger.approve(plan["id"], store, catalog, acknowledge=True)
    assert approved["state"] == "SUBMITTED"
    again = ledger.approve(plan["id"], store, catalog, acknowledge=True)
    assert again["candidate_job_id"] == approved["candidate_job_id"]
    assert store.get(approved["candidate_job_id"])["parameters"]["workers"] == 0
    assert store.get(jid)["status"] == "failed"
    assert len(store.list()) == 2


def test_verification_requires_explicit_workers_provenance(tmp_path):
    store, incidents, ledger, catalog, _ = make_failed_job(tmp_path)
    p = ledger.approve(ledger.propose(incidents.list(state="open")[0]["id"],
                                      incidents, store, catalog)["id"],
                       store, catalog, acknowledge=True)
    c = store.acquire("worker", 120)
    assert c["id"] == p["candidate_job_id"]
    a = create_attempt_dir(tmp_path / "artifacts", c["id"], c["attempts"])
    result = {"kind": "yolo_val", "precision": .6, "recall": .5,
              "map50": .7, "map50_95": .4, "workers_requested": 0,
              "artifact_attempt": c["attempts"],
              "artifact_dir": relative_attempt_dir(tmp_path / "artifacts", a, c["id"])}
    atomic_json(a / "result.json", result)
    store.complete(c["id"], "worker", result, attempt=c["attempts"])
    assert ledger.verify(p["id"], store, tmp_path / "artifacts")["state"] == "VERIFIED"
    # Tampering in the job result must prevent verification.
    with store.connect() as db:
        bad = {k: v for k, v in result.items() if k != "workers_requested"}
        db.execute("UPDATE jobs SET result_json=? WHERE id=?", (json.dumps(bad), c["id"]))
    assert ledger.verify(p["id"], store, tmp_path / "artifacts")["state"] == "UNVERIFIED"


def test_yolo_validation_passes_workers_zero_to_backend(sandbox, tmp_path, monkeypatch):
    _, catalog, _ = sandbox
    weights = tmp_path / "yolo.pt"
    weights.write_bytes(b"mock-only")
    catalog["models"]["yolo"] = {"path": str(weights)}
    seen = []
    class MockYOLO:
        task = "detect"
        def __init__(self, path):
            pass
        def val(self, **kwargs):
            seen.append(kwargs)
            return types.SimpleNamespace(box=types.SimpleNamespace(mp=.6, mr=.5, map50=.7, map=.4))
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=MockYOLO))
    res = yolo_validate(catalog, "lab", "yolo", tmp_path, {"device": "0", "batch": 32, "workers": 0})
    assert seen[-1]["workers"] == 0
    assert res["workers_requested"] == 0
    yolo_validate(catalog, "lab", "yolo", tmp_path, {"device": "0", "batch": 32})
    assert "workers" not in seen[-1]  # preserve original default


def test_api_accepts_bounded_workers_and_requires_independent_operator(tmp_path, monkeypatch):
    store, incidents, ledger, cat, jid = make_failed_job(tmp_path)
    cfg = tmp_path / "catalog.json"
    cfg.write_text(json.dumps(cat), encoding="utf-8")
    settings = Settings(db_path=store.path, catalog_path=cfg,
                        artifact_root=tmp_path / "artifacts", api_key="integration_test_secure_key")
    monkeypatch.setenv("ROBOTOPS_OPERATOR_KEY", "unique_operator_secret_123456789")
    api = TestClient(create_app(settings))
    h = {"X-API-Key": settings.api_key}
    body = {"kind": "yolo_val", "dataset_id": "coco128", "model_id": "yolo11n",
            "device": "0", "batch": 32, "imgsz": 960, "workers": 0}
    assert api.post("/v1/jobs", headers=h, json={**body, "workers": 9}).status_code == 422
    assert api.post("/v1/jobs", headers=h, json={**body, "workers": -1}).status_code == 422
    accepted = api.post("/v1/jobs", headers=h, json=body)
    assert accepted.status_code == 201
    assert accepted.json()["parameters"]["workers"] == 0
    incident_id = incidents.list(state="open")[0]["id"]
    proposal = api.post(f"/v1/incidents/{incident_id}/remediation", headers=h)
    assert proposal.status_code == 201, proposal.text
    pid = proposal.json()["id"]
    assert api.post(f"/v1/remediations/{pid}/approve", headers=h,
                    json={"acknowledge": True}).status_code == 403
    approved = api.post(f"/v1/remediations/{pid}/approve",
                        headers={**h, "X-Operator-Key": "unique_operator_secret_123456789"},
                        json={"acknowledge": True})
    assert approved.status_code == 200, approved.text
