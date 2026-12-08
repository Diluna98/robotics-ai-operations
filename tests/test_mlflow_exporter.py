"""No MLflow server or GPU required for exporter logic tests."""
from pathlib import Path
from types import SimpleNamespace
import pytest
from robotics_ai_ops.mlflow_exporter import (
    init_export_table, pending_job_ids, get_record, sync_one, sync_available, numeric_metrics,
)
from robotics_ai_ops.store import Store


class FakeClient:
    def __init__(self, fail_on_artifact=False):
        self.run_ids = []
        self.metrics = {}
        self.parameters = {}
        self.tags = {}
        self.artifacts = []
        self.fail_on_artifact = fail_on_artifact

    def get_experiment_by_name(self, name):
        return SimpleNamespace(experiment_id="1")

    def create_experiment(self, name):
        return "1"

    def search_runs(self, experiment_ids, filter_string, max_results):
        return []

    def create_run(self, experiment_id, tags):
        self.run_ids.append("test-run-id")
        return SimpleNamespace(info=SimpleNamespace(run_id="test-run-id"))

    def set_tag(self, run_id, key, value):
        self.tags[key] = value

    def log_param(self, run_id, key, value):
        self.parameters[key] = value

    def log_metric(self, run_id, key, value):
        self.metrics[key] = value

    def set_terminated(self, run_id, status):
        self.tags["mlflow_status"] = status

    def log_artifact(self, run_id, path, artifact_path):
        if self.fail_on_artifact:
            raise ConnectionError("tracking server down")
        self.artifacts.append((Path(path).name, artifact_path))


def make_completed_job(tmp_path, status="succeeded"):
    store = Store(tmp_path / "jobs.sqlite3")
    init_export_table(store)
    j = store.submit("yolo_val", "coco128", "yolo11n", parameters={"device":"0"})
    acquired = store.acquire("worker1", 30)
    assert acquired["id"] == j["id"]
    root = tmp_path / "artifacts"
    path = root / j["id"]
    path.mkdir(parents=True)
    if status == "succeeded":
        (path / "result.json").write_text('{"map50":0.68}')
        store.complete(j["id"], "worker1", {"map50":0.68, "duration_s":16.2,
                                                 "telemetry":{"gpu_memory_peak_mib":2201}}, attempt=1)
    else:
        store.fail(j["id"], "worker1", "Invalid weights", retryable=False, attempt=1)
    return store, root, j["id"]


def test_successful_export_records_metrics_and_artifacts(tmp_path):
    store, root, job_id = make_completed_job(tmp_path)
    client = FakeClient()
    assert pending_job_ids(store) == [job_id]
    run_id = sync_one(store, root, client, "robotics-ai-ops", job_id)
    assert run_id == "test-run-id"
    assert client.metrics["map50"] == 0.68
    assert client.metrics["gpu_memory_peak_mib"] == 2201
    assert client.parameters["request_device"] == "0"
    assert ("result.json", "robotops") in client.artifacts
    assert get_record(store, job_id)["state"] == "synced"
    assert client.tags["mlflow_status"] == "FINISHED"
    assert pending_job_ids(store) == []
    assert len(client.run_ids) == 1


def test_existing_export_is_not_duplicated(tmp_path):
    store, root, job_id = make_completed_job(tmp_path)
    client = FakeClient()
    assert sync_available(store, root, client, "lab") == (1, 0)
    assert sync_available(store, root, client, "lab") == (0, 0)
    assert len(client.run_ids) == 1


def test_tracking_server_failure_keeps_job_successful(tmp_path):
    store, root, job_id = make_completed_job(tmp_path)
    client = FakeClient(fail_on_artifact=True)
    with pytest.raises(ConnectionError):
        sync_one(store, root, client, "lab", job_id)
    assert store.get(job_id)["status"] == "succeeded"
    record = get_record(store, job_id)
    assert record["state"] == "pending"
    assert record["mlflow_run_id"] == "test-run-id"
    assert pending_job_ids(store) == []  # exponential retry delay
    client.fail_on_artifact = False
    # Explicit replay can reuse run ID once retry time passes
    with store.connect() as db:
        db.execute("UPDATE mlflow_exports SET next_attempt_at=0 WHERE job_id=?", (job_id,))
    assert sync_one(store, root, client, "lab", job_id) == "test-run-id"
    assert len(client.run_ids) == 1
    assert get_record(store, job_id)["state"] == "synced"


def test_failed_job_exported_with_error_tag(tmp_path):
    store, root, job_id = make_completed_job(tmp_path, "failed")
    client = FakeClient()
    sync_one(store, root, client, "lab", job_id)
    assert client.tags["robotops_status"] == "failed"
    assert "Invalid weights" in client.tags["robotops_error"]
    assert client.tags["mlflow_status"] == "FAILED"


def test_numeric_metrics_omits_nonfinite_and_boolean():
    job = {"attempts":1,"result":{"precision":float('nan'),"recall":False,
                                   "map50":0.7,"telemetry":{"gpu_memory_peak_mib":float('inf')}}}
    metrics = numeric_metrics(job)
    assert metrics == {"map50":0.7,"attempts":1.0}


def test_pending_only_completed(tmp_path):
    store = Store(tmp_path / "db.sqlite3")
    init_export_table(store)
    store.submit("dataset_audit", "lab")
    assert pending_job_ids(store) == []
