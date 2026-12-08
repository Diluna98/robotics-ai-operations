from pathlib import Path
import pytest
from robotics_ai_ops import post_eval_crash_probe_worker as probe


def test_exact_target_first_attempt_crashes_after_evaluation(monkeypatch, tmp_path):
    target = "a" * 32
    monkeypatch.setenv("ROBOTOPS_POST_EVAL_CRASH_JOB_ID", target)
    sequence = []
    def evaluate(job, catalog, artifact_dir):
        (artifact_dir / "model_output.txt").write_text("finished")
        sequence.append("evaluated")
        return {"map50": 0.6}
    def terminate(code):
        sequence.append(f"exit:{code}")
        raise SystemExit(code)
    fn = probe.crash_after_evaluation(evaluate, terminate)
    with pytest.raises(SystemExit) as exc:
        fn({"id": target, "attempts": 1}, {}, tmp_path)
    assert exc.value.code == 79
    assert sequence == ["evaluated", "exit:79"]
    assert (tmp_path / "model_output.txt").read_text() == "finished"


def test_other_job_or_retry_does_not_crash(monkeypatch, tmp_path):
    target = "a" * 32
    monkeypatch.setenv("ROBOTOPS_POST_EVAL_CRASH_JOB_ID", target)
    fn = probe.crash_after_evaluation(lambda *a: {"ok": True}, lambda _: pytest.fail("must not exit"))
    assert fn({"id": "b"*32, "attempts": 1}, {}, tmp_path) == {"ok": True}
    assert fn({"id": target, "attempts": 2}, {}, tmp_path) == {"ok": True}


def test_fails_closed_without_valid_job_id(monkeypatch):
    monkeypatch.setenv("ROBOTOPS_POST_EVAL_CRASH_JOB_ID", "unqualified")
    with pytest.raises(SystemExit, match="Explicit 32 character job ID"):
        probe.main()
