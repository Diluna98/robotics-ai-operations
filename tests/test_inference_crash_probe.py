import json
from pathlib import Path
import pytest
from robotics_ai_ops.inference_crash_probe_worker import (
    make_crashing_evaluator, CRASH_AFTER_BATCHES, EXIT_CODE
)
from robotics_ai_ops.inflight_recovery_verify import verify
from robotics_ai_ops.store import Store
from robotics_ai_ops.artifacts import create_attempt_dir, atomic_json, relative_attempt_dir

TARGET = "a" * 32


def fixture_catalog(tmp_path):
    root = tmp_path / "dataset"
    (root / "images" / "val").mkdir(parents=True)
    (root / "images" / "val" / "test.jpg").write_bytes(b"not used in fake val")
    (root / "data.yaml").write_text("val: images/val\nnames: [object]\n", encoding="utf-8")
    weights = tmp_path / "model.pt"
    weights.write_bytes(b"fake")
    return {"datasets": {"lab": {"root": str(root), "yaml": "data.yaml"}},
            "models": {"detector": {"path": str(weights)}}}


class FakeYOLO:
    task = "detect"

    def __init__(self, path):
        self.callbacks = {}

    def add_callback(self, event, callback):
        self.callbacks[event] = callback

    def val(self, **kwargs):
        for _ in range(10):
            self.callbacks["on_val_batch_end"](self)
        return {}


def test_termination_during_realistic_validation_batch_sequence(tmp_path):
    events = []
    def terminate(code):
        events.append(code)
        raise SystemExit(code)
    probe = make_crashing_evaluator(TARGET, FakeYOLO, terminate)
    job = {"id": TARGET, "attempts": 1, "kind": "yolo_val", "dataset_id": "lab",
           "model_id": "detector", "parameters": {"device": "0", "batch": 4}}
    with pytest.raises(SystemExit) as exc:
        probe(job, fixture_catalog(tmp_path), tmp_path)
    assert exc.value.code == EXIT_CODE
    assert events == [EXIT_CODE]
    marker = json.loads((tmp_path / "inflight_fault_marker.json").read_text())
    assert marker["completed_validation_batches"] == CRASH_AFTER_BATCHES
    assert marker["published"] is False


@pytest.mark.parametrize("job_changes", [
    {"id": "b" * 32}, {"attempts": 2}, {"kind": "dataset_audit"}
])
def test_probe_rejects_unexpected_job(tmp_path, job_changes):
    job = {"id": TARGET, "attempts": 1, "kind": "yolo_val", "dataset_id": "lab",
           "model_id": "detector", "parameters": {"device": "0"}}
    job.update(job_changes)
    probe = make_crashing_evaluator(TARGET, FakeYOLO, lambda _: pytest.fail("must not terminate"))
    with pytest.raises(Exception, match="unexpected job"):
        probe(job, fixture_catalog(tmp_path), tmp_path)


def test_invalid_target_refused():
    with pytest.raises(ValueError):
        make_crashing_evaluator("not a job")


def test_end_of_validation_without_fault_point_fails_closed(tmp_path):
    class TooFewBatches(FakeYOLO):
        def val(self, **kwargs):
            self.callbacks["on_val_batch_end"](self)
    probe = make_crashing_evaluator(TARGET, TooFewBatches, lambda _: pytest.fail("must not terminate"))
    job = {"id": TARGET, "attempts": 1, "kind": "yolo_val", "dataset_id": "lab",
           "model_id": "detector", "parameters": {"device": "0"}}
    with pytest.raises(RuntimeError, match="Fault point not reached"):
        probe(job, fixture_catalog(tmp_path), tmp_path)


def test_recovery_verifier_checks_private_failed_attempt(tmp_path):
    store = Store(tmp_path / "db.sqlite")
    job = store.submit("yolo_val", "lab", "detector", {"device": "0"})
    store_id = job["id"]
    first = store.acquire("worker1", 10)
    old = create_attempt_dir(tmp_path / "artifacts", store_id, 1)
    atomic_json(old / "inflight_fault_marker.json", {"job_id": store_id,
                "attempt": 1, "completed_validation_batches": 3})
    second = store.acquire("worker2", 10, now=(first["lease_until"] + 1))
    new = create_attempt_dir(tmp_path / "artifacts", store_id, 2)
    result = {"artifact_attempt": 2,
              "artifact_dir": relative_attempt_dir(tmp_path / "artifacts", new, store_id)}
    atomic_json(new / "result.json", result)
    # lease must be valid at completion (we simulate a near term lease)
    import time
    with store.connect() as db:
        db.execute("UPDATE jobs SET lease_until=? WHERE id=?", (time.time() + 100, store_id))
    store.complete(store_id, "worker2", result, attempt=2)
    assertion = verify(store_id, store, tmp_path / "artifacts")
    assert assertion["status"] == "PASS"
    assert assertion["committed_attempt"] == new.name
    (new / "inflight_fault_marker.json").write_text("{}")
    with pytest.raises(AssertionError, match="leaked"):
        verify(store_id, store, tmp_path / "artifacts")
