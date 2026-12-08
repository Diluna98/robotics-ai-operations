"""Failure injection for independently versioned GPU job artifacts."""
import json
import time
from pathlib import Path

import pytest
from robotics_ai_ops.artifacts import (
    create_attempt_dir, atomic_json, committed_artifact_dir, relative_attempt_dir,
)
from robotics_ai_ops.store import Store
from robotics_ai_ops import worker
from robotics_ai_ops.mlflow_exporter import sync_one, init_export_table


class FastSampler:
    def __init__(self, path, period_s):
        self.path = Path(path)

    def start(self):
        return self

    def stop(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("timestamp,utilization.gpu\n", encoding="utf-8")
        return {"samples": 0, "telemetry_csv": self.path.name}


def test_attempt_directories_are_unique_and_private(sandbox):
    settings, _, _ = sandbox
    job_id = "a" * 32
    first = create_attempt_dir(settings.artifact_root, job_id, 1)
    second = create_attempt_dir(settings.artifact_root, job_id, 2)
    assert first != second
    assert first.parent == second.parent
    assert relative_attempt_dir(settings.artifact_root, first, job_id).startswith("attempts/attempt-0001-")
    assert not (settings.artifact_root / job_id / "result.json").exists()


def test_invalid_artifact_reference_rejected(tmp_path):
    job = {"id": "a" * 32, "status": "succeeded", "result": {"artifact_dir": "../../other"}}
    with pytest.raises(ValueError, match="Invalid committed artifact path"):
        committed_artifact_dir(job, tmp_path)


def test_atomic_json_leaves_only_complete_file(tmp_path):
    path = tmp_path / "result.json"
    atomic_json(path, {"passed": True})
    atomic_json(path, {"passed": False, "count": 100})
    assert json.loads(path.read_text()) == {"passed": False, "count": 100}
    assert list(tmp_path.iterdir()) == [path]


def test_fencing_same_worker_retries(sandbox):
    settings, _, _ = sandbox
    store = Store(settings.db_path)
    job = store.submit("dataset_audit", "lab")
    first = store.acquire("same-worker", 120)
    assert first["attempts"] == 1
    with store.connect() as db:
        db.execute("UPDATE jobs SET lease_until=? WHERE id=?", (time.time() - 10, job["id"]))
    second = store.acquire("same-worker", 120)
    assert second["attempts"] == 2
    assert not store.heartbeat(job["id"], "same-worker", 120, attempt=1)
    with pytest.raises(RuntimeError, match="no longer owned"):
        store.complete(job["id"], "same-worker", {"x": "stale"}, attempt=1)
    with pytest.raises(RuntimeError, match="no longer owned"):
        store.fail(job["id"], "same-worker", "stale failure", attempt=1)
    store.complete(job["id"], "same-worker", {"x": "new"}, attempt=2)
    assert store.get(job["id"])["result"]["x"] == "new"


def test_cannot_complete_after_lease_expires_without_reclaim(sandbox):
    settings, _, _ = sandbox
    store = Store(settings.db_path)
    job = store.submit("dataset_audit", "lab")
    store.acquire("worker", 120)
    with store.connect() as db:
        db.execute("UPDATE jobs SET lease_until=? WHERE id=?", (time.time() - 2, job["id"]))
    with pytest.raises(RuntimeError, match="no longer owned"):
        store.complete(job["id"], "worker", {"passed": True}, attempt=1)
    assert store.get(job["id"])["status"] == "running"


def test_successful_worker_commits_pointer_and_compatibility_aliases(sandbox, monkeypatch):
    settings, catalog, _ = sandbox
    monkeypatch.setattr(worker, "GpuSampler", FastSampler)
    store = Store(settings.db_path)
    job = store.submit("dataset_audit", "lab")
    assert worker.run_once(store, catalog, settings, "worker")
    saved = store.get(job["id"])
    assert saved["status"] == "succeeded"
    assert saved["result"]["artifact_attempt"] == 1
    committed = committed_artifact_dir(saved, settings.artifact_root)
    assert committed.is_dir() and committed.parent.name == "attempts"
    assert json.loads((committed / "result.json").read_text()) == saved["result"]
    assert (settings.artifact_root / job["id"] / "result.json").is_file()
    assert (settings.artifact_root / job["id"] / "gpu_telemetry.csv").is_file()


def test_partial_output_after_abrupt_crash_never_published(sandbox, monkeypatch):
    settings, catalog, _ = sandbox
    monkeypatch.setattr(worker, "GpuSampler", FastSampler)
    store = Store(settings.db_path)
    job = store.submit("dataset_audit", "lab")
    calls = []

    def fake_evaluation(j, c, path):
        calls.append(path)
        (path / "yolo_val").mkdir()
        if j["attempts"] == 1:
            (path / "yolo_val" / "partial.txt").write_text("INCOMPLETE")
            raise KeyboardInterrupt("simulated GPU worker crash")
        (path / "yolo_val" / "complete.txt").write_text("COMPLETE")
        return {"kind": "dataset_audit", "passed": True, "duration_s": 1.0}

    monkeypatch.setattr(worker, "evaluate", fake_evaluation)
    with pytest.raises(KeyboardInterrupt, match="simulated GPU worker crash"):
        worker.run_once(store, catalog, settings, "old")
    assert store.get(job["id"])["status"] == "running"
    assert not (settings.artifact_root / job["id"] / "result.json").exists()
    with store.connect() as db:
        db.execute("UPDATE jobs SET lease_until=? WHERE id=?", (time.time() - 5, job["id"]))
    assert worker.run_once(store, catalog, settings, "new")
    saved = store.get(job["id"])
    assert saved["status"] == "succeeded" and saved["attempts"] == 2
    published = committed_artifact_dir(saved, settings.artifact_root)
    assert published == calls[1]
    assert (calls[0] / "yolo_val" / "partial.txt").is_file()
    assert not (published / "yolo_val" / "partial.txt").exists()
    assert [e["event"] for e in store.events(job["id"])] == [
        "submitted", "claimed", "claimed", "completed"]


def test_crash_before_commit_leaves_unpublished_artifacts(sandbox, monkeypatch):
    settings, catalog, _ = sandbox
    monkeypatch.setattr(worker, "GpuSampler", FastSampler)
    store = Store(settings.db_path)
    job = store.submit("dataset_audit", "lab")
    original_complete = store.complete

    def fail_commit(*args, **kwargs):
        raise OSError("simulated failure before database commit")

    monkeypatch.setattr(store, "complete", fail_commit)
    with pytest.raises(OSError, match="before database commit"):
        worker.run_once(store, catalog, settings, "first")
    assert store.get(job["id"])["status"] == "running"
    assert not (settings.artifact_root / job["id"] / "result.json").exists()
    with store.connect() as db:
        db.execute("UPDATE jobs SET lease_until=? WHERE id=?", (time.time()-1, job["id"]))
    monkeypatch.setattr(store, "complete", original_complete)
    assert worker.run_once(store, catalog, settings, "second")
    saved = store.get(job["id"])
    assert saved["status"] == "succeeded"
    assert saved["result"]["artifact_attempt"] == 2


class ExportCapture:
    def __init__(self):
        self.artifacts = []
        self.run_id = "run123"
    def get_experiment_by_name(self, name):
        return type("E", (), {"experiment_id": "1"})()
    def search_runs(self, *args, **kwargs):
        return []
    def create_run(self, *args, **kwargs):
        return type("O", (), {"info": type("I", (), {"run_id": self.run_id})()})()
    def set_tag(self, *args):
        pass
    def log_param(self, *args):
        pass
    def log_metric(self, *args):
        pass
    def set_terminated(self, *args, **kwargs):
        pass
    def log_artifact(self, run_id, path, artifact_path):
        self.artifacts.append((Path(path).name, Path(path).read_text()))


def test_mlflow_uses_committed_attempt_not_poisoned_legacy_alias(sandbox, monkeypatch):
    settings, catalog, _ = sandbox
    monkeypatch.setattr(worker, "GpuSampler", FastSampler)
    store = Store(settings.db_path)
    job = store.submit("dataset_audit", "lab")
    init_export_table(store)
    worker.run_once(store, catalog, settings, "worker")
    root = settings.artifact_root / job["id"]
    (root / "result.json").write_text('{"poisoned": true}')
    client = ExportCapture()
    sync_one(store, settings.artifact_root, client, "lab", job["id"])
    published_result = next(content for name, content in client.artifacts if name == "result.json")
    assert json.loads(published_result)["passed"] is True
    assert "poisoned" not in published_result


def test_committed_results_survive_alias_copy_failure(sandbox, monkeypatch):
    settings, catalog, _ = sandbox
    monkeypatch.setattr(worker, "GpuSampler", FastSampler)
    store = Store(settings.db_path)
    job = store.submit("dataset_audit", "lab")

    def no_legacy_copy(*args, **kwargs):
        raise OSError("read only compatibility alias")

    monkeypatch.setattr(worker, "write_legacy_aliases", no_legacy_copy)
    assert worker.run_once(store, catalog, settings, "worker")
    saved = store.get(job["id"])
    assert saved["status"] == "succeeded"
    assert (committed_artifact_dir(saved, settings.artifact_root) / "result.json").exists()
    assert not (settings.artifact_root / job["id"] / "result.json").exists()
    init_export_table(store)
    client = ExportCapture()
    sync_one(store, settings.artifact_root, client, "lab", job["id"])
    assert any(name == "result.json" for name, _ in client.artifacts)
