from types import SimpleNamespace
import pytest
from robotics_ai_ops.slurm_launcher import submit

class FakeStore:
    def __init__(self,jobs):self.jobs=jobs
    def connect(self):
        jobs = self.jobs
        class Context:
            def __enter__(self):return self
            def __exit__(self,*args):return None
            def execute(self,*args):return self
            def fetchall(self):return jobs
        return Context()

def run_ok(cmd,**kwargs):
    assert cmd[0]=="sbatch"
    assert cmd[-1]=="--wrap=robotops-worker --once"
    assert kwargs["check"] is True
    return SimpleNamespace(stdout="42\n")

JID="a"*32
JOB={"id":JID,"kind":"dataset_audit","status":"queued"}

def test_slurm_submission_is_constrained():
    assert submit(JID,store=FakeStore([JOB]),executor=run_ok)["slurm_job_id"]=="42"

def test_slurm_rejects_ambiguous_queue():
    with pytest.raises(ValueError):submit(JID,store=FakeStore([JOB,dict(JOB,id="b"*32)]),executor=run_ok)

def test_slurm_rejects_gpu_job_and_running_job():
    with pytest.raises(ValueError):submit(JID,store=FakeStore([dict(JOB,kind="yolo_val")]),executor=run_ok)
    with pytest.raises(ValueError):submit(JID,store=FakeStore([dict(JOB,status="running")]),executor=run_ok)

def test_slurm_rejects_command_injection_in_id():
    with pytest.raises(ValueError):submit("a;rm",store=FakeStore([JOB]),executor=run_ok)
