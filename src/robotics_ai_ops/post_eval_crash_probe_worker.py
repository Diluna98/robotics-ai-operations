"""Opt-in laboratory crash injection AFTER a real evaluator has written outputs.

This entry point is not used by the normal worker. It requires a precise job ID
and crashes only on the first attempt for that job. Never deploy as a service.
"""
import logging
import os
import re
from . import worker

LOG = logging.getLogger("robotics_ai_ops.post_eval_crash_probe")


def crash_after_evaluation(original, terminate=os._exit):
    def wrapped(job, catalog, artifact_dir):
        target = os.environ.get("ROBOTOPS_POST_EVAL_CRASH_JOB_ID", "")
        result = original(job, catalog, artifact_dir)
        if job["id"] == target and job["attempts"] == 1:
            LOG.error("RECOVERY_POST_EVAL_CRASH job=%s attempt=1 outputs=%s",
                      target, artifact_dir, extra={})
            # Exit without executing worker.finalize(); this simulates a sudden
            # process death between successful evaluation and DB publication.
            terminate(79)
        return result
    return wrapped


def main():
    target = os.environ.get("ROBOTOPS_POST_EVAL_CRASH_JOB_ID", "")
    if not re.fullmatch(r"[0-9a-f]{32}", target):
        raise SystemExit("Explicit 32 character job ID required for post evaluation crash probe")
    worker.evaluate = crash_after_evaluation(worker.evaluate)
    worker.main()


if __name__ == "__main__":
    main()
