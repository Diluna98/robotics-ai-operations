"""Opt-in laboratory crash recovery probe.

This wrapper does not change the production worker or job API.  Run it only
in a temporary, named one-off container, for exactly one known test job ID.
"""
import logging
import os
import time
from . import worker

logger = logging.getLogger("robotics_ai_ops.recovery_probe")


def probe_evaluator(original):
    """Wrap an evaluator, holding only the first claim for one exact job ID."""
    def evaluate_with_probe(job, catalog, artifact_dir):
        target = os.environ.get("ROBOTOPS_RECOVERY_PROBE_JOB_ID", "").strip()
        if target and job["id"] == target and job["attempts"] == 1:
            raw = os.environ.get("ROBOTOPS_RECOVERY_PROBE_HOLD_SECONDS", "")
            try:
                seconds = float(raw)
            except ValueError as exc:
                raise RuntimeError("Invalid recovery probe hold duration") from exc
            if not (1 <= seconds <= 120):
                raise RuntimeError("Recovery probe hold must be between 1 and 120 seconds")
            logger.warning("RECOVERY_PROBE_HOLD job=%s attempt=1 seconds=%.1f", target, seconds)
            time.sleep(seconds)
        return original(job, catalog, artifact_dir)
    return evaluate_with_probe


def main():
    if not os.environ.get("ROBOTOPS_RECOVERY_PROBE_JOB_ID"):
        raise SystemExit("Refusing to run recovery probe without an explicit job ID")
    if not os.environ.get("ROBOTOPS_RECOVERY_PROBE_HOLD_SECONDS"):
        raise SystemExit("Refusing to run recovery probe without a hold duration")
    worker.evaluate = probe_evaluator(worker.evaluate)
    worker.main()


if __name__ == "__main__":
    main()
