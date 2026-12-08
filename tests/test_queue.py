from robotics_ai_ops.store import Store


def test_acquire_complete_and_events(sandbox):
    s=Store(sandbox[0].db_path)
    a=s.submit("dataset_audit","lab")
    job=s.acquire("worker1",120)
    assert job["id"]==a["id"] and job["attempts"]==1
    assert s.acquire("worker2",120) is None
    assert s.heartbeat(job["id"],"worker1",120,attempt=1)
    assert not s.heartbeat(job["id"],"worker2",120,attempt=1)
    s.complete(job["id"],"worker1",{"accuracy":0.9},attempt=1)
    assert s.get(job["id"])["result"]["accuracy"]==0.9
    assert s.get(job["id"])["status"]=="succeeded"
    assert [e["event"] for e in s.events(job["id"])]==["submitted","claimed","completed"]
    assert s.acquire("worker2",120) is None


def test_expired_lease_reclaimed_and_exhausted(sandbox):
    s=Store(sandbox[0].db_path)
    job=s.submit("dataset_audit","lab",max_attempts=2)
    first=s.acquire("crashed",1,now=100.0)
    assert first["id"]==job["id"]
    second=s.acquire("replacement",1,now=102.0)
    assert second["attempts"]==2 and second["worker_id"]=="replacement"
    assert s.acquire("another",1,now=104.0) is None
    failed=s.get(job["id"])
    assert failed["status"]=="failed"
    assert "lease expired" in failed["error"].lower()


def test_retryable_failure_and_terminal_failure(sandbox):
    s=Store(sandbox[0].db_path)
    job=s.submit("dataset_audit","lab",max_attempts=2)
    s.acquire("worker",120)
    s.fail(job["id"],"worker","transient",retryable=True,attempt=1)
    assert s.get(job["id"])["status"]=="queued"
    assert s.acquire("worker",120)["attempts"]==2
    s.fail(job["id"],"worker","transient",retryable=True,attempt=2)
    assert s.get(job["id"])["status"]=="failed"
    assert s.get(job["id"])["attempts"]==2


def test_no_stale_owner_can_complete(sandbox):
    s=Store(sandbox[0].db_path)
    job=s.submit("dataset_audit","lab")
    s.acquire("worker1",120)
    import pytest
    with pytest.raises(RuntimeError):
        s.complete(job["id"],"worker2",{},attempt=1)
    assert s.get(job["id"])["status"]=="running"
