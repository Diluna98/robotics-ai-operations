from pathlib import Path
import pytest
from robotics_ai_ops import recovery_probe_worker as probe


def _wrapped(monkeypatch, job_id="job123", attempts=1, target="job123", seconds="30"):
    calls=[]
    sleeps=[]
    monkeypatch.setenv("ROBOTOPS_RECOVERY_PROBE_JOB_ID", target)
    monkeypatch.setenv("ROBOTOPS_RECOVERY_PROBE_HOLD_SECONDS", seconds)
    monkeypatch.setattr(probe.time, "sleep", lambda seconds: sleeps.append(seconds))
    def run(job, catalog, artifact_dir):
        calls.append(job["id"])
        return {"ok": True}
    result=probe.probe_evaluator(run)({"id": job_id, "attempts": attempts}, {}, Path("."))
    return result, calls, sleeps


def test_first_attempt_of_explicit_job_is_held(monkeypatch):
    result, calls, sleeps=_wrapped(monkeypatch)
    assert result == {"ok": True}
    assert calls == ["job123"]
    assert sleeps == [30.0]


def test_unrelated_job_is_never_delayed(monkeypatch):
    _, calls, sleeps=_wrapped(monkeypatch, job_id="different")
    assert calls == ["different"]
    assert sleeps == []


def test_second_attempt_not_delayed(monkeypatch):
    _, calls, sleeps=_wrapped(monkeypatch, attempts=2)
    assert calls == ["job123"]
    assert sleeps == []


def test_missing_target_does_not_delay(monkeypatch):
    _, _, sleeps=_wrapped(monkeypatch, target="")
    assert sleeps == []


def test_rejects_bad_hold_configuration(monkeypatch):
    monkeypatch.setenv("ROBOTOPS_RECOVERY_PROBE_JOB_ID", "job123")
    monkeypatch.setenv("ROBOTOPS_RECOVERY_PROBE_HOLD_SECONDS", "unbounded")
    fn=probe.probe_evaluator(lambda *a: {"ok": True})
    with pytest.raises(RuntimeError, match="Invalid recovery probe"):
        fn({"id":"job123", "attempts":1}, {}, Path("."))


def test_fails_closed_without_job_identifier(monkeypatch):
    monkeypatch.delenv("ROBOTOPS_RECOVERY_PROBE_JOB_ID", raising=False)
    with pytest.raises(SystemExit, match="explicit job ID"):
        probe.main()
