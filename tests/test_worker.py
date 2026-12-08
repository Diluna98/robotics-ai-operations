from robotics_ai_ops.store import Store
from robotics_ai_ops.worker import run_once


def test_full_worker_api_result_cycle(sandbox, client, auth):
    settings,catalog,_=sandbox
    job=client.post("/v1/jobs", headers=auth,
                    json={"kind":"dataset_audit","dataset_id":"lab"}).json()
    store=Store(settings.db_path)
    assert run_once(store,catalog,settings,"test-worker")
    assert not run_once(store,catalog,settings,"test-worker")
    details=client.get(f"/v1/jobs/{job['id']}",headers=auth).json()
    assert details["status"]=="succeeded"
    assert details["result"]["valid_boxes"]==1
    assert (settings.artifact_root / job["id"] / "result.json").exists()
    assert (settings.artifact_root / job["id"] / "gpu_telemetry.csv").exists()
    assert client.get(f"/v1/jobs/{job['id']}/result", headers=auth).json()["passed"]
    assert [e["event"] for e in store.events(job["id"])]==["submitted","claimed","completed"]


def test_worker_reports_failed_input(sandbox):
    settings,catalog,root=sandbox
    (root / "data.yaml").unlink()
    store=Store(settings.db_path)
    job=store.submit("dataset_audit","lab")
    assert run_once(store,catalog,settings,"test-worker")
    assert store.get(job["id"])["status"]=="failed"
    assert "missing" in store.get(job["id"])["error"]
