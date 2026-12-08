"""One shot laboratory worker that exits in the middle of YOLO validation.

This is intentionally NOT imported by or registered as a normal worker. The
operator must select one exact job ID. The process terminates at the third
completed validation batch, after real model inference has occurred and before
validation completes. Never run on a shared production queue.
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import Callable

from . import worker
from .artifacts import atomic_json
from .evaluation import _dataset_info, EvaluationError
from .settings import model_entry

LOG = logging.getLogger("robotics_ai_ops.inference_crash_probe")
EXIT_CODE = 83
CRASH_AFTER_BATCHES = 3


def make_crashing_evaluator(
    target_id: str,
    make_model: Callable | None = None,
    terminate: Callable[[int], None] = os._exit,
):
    """Return a test-only evaluator; refuse any unexpected job/attempt.

    Parameters are injectable for testing the fault point without loading CUDA.
    """
    if not re.fullmatch(r"[0-9a-f]{32}", target_id):
        raise ValueError("An exact 32 character hexadecimal job ID is required")

    def evaluate_with_crash(job: dict, catalog: dict, artifact_dir: Path):
        if job.get("id") != target_id or job.get("attempts") != 1 or job.get("kind") != "yolo_val":
            raise EvaluationError("Crash probe refuses to execute an unexpected job or attempt")
        _, dataset_yaml, _, _ = _dataset_info(catalog, job["dataset_id"])
        weights = model_entry(catalog, job["model_id"])
        if not weights.is_file():
            raise EvaluationError("Registered model weights file is missing")

        factory = make_model
        if factory is None:
            from ultralytics import YOLO
            factory = YOLO
        model = factory(str(weights))
        if getattr(model, "task", None) != "detect":
            raise EvaluationError("Crash probe requires an object detection model")

        counts = {"batches": 0}

        def on_validation_batch_end(validator):
            counts["batches"] += 1
            if counts["batches"] == CRASH_AFTER_BATCHES:
                marker = {
                    "injection": "after_validation_batch",
                    "job_id": target_id,
                    "attempt": 1,
                    "completed_validation_batches": counts["batches"],
                    "device_requested": str(job["parameters"].get("device")),
                    "published": False,
                }
                # This marker belongs to an isolated UNCOMMITTED attempt.
                atomic_json(Path(artifact_dir) / "inflight_fault_marker.json", marker)
                LOG.error("RECOVERY_INFLIGHT_CRASH job=%s attempt=1 batches=%d",
                          target_id, counts["batches"])
                logging.shutdown()
                terminate(EXIT_CODE)
                # In production the above exits. Tests inject a terminator
                # that raises SystemExit. Refuse success if it unexpectedly returns.
                raise RuntimeError("Injected termination unexpectedly returned")

        model.add_callback("on_val_batch_end", on_validation_batch_end)
        params = job["parameters"]
        model.val(
            data=str(dataset_yaml), imgsz=params.get("imgsz", 640),
            batch=params.get("batch", 4), device=params.get("device", "cpu"),
            split="val", plots=False, verbose=False,
            project=str(artifact_dir), name="yolo_val", exist_ok=True,
        )
        # Do not silently report a successful run if the installed Ultralytics
        # version did not trigger the callback.
        raise RuntimeError("Fault point not reached: validation completed without three batch callbacks")

    return evaluate_with_crash


def main():
    target = os.environ.get("ROBOTOPS_INFLIGHT_CRASH_JOB_ID", "")
    if not re.fullmatch(r"[0-9a-f]{32}", target):
        raise SystemExit("An explicit 32 character job ID is required for fault injection")
    worker.evaluate = make_crashing_evaluator(target)
    worker.main(["--once"])


if __name__ == "__main__":
    main()
