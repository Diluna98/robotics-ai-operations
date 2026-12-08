"""Independent durable job worker with lease heartbeat and structured audit events."""
import argparse
import json
import logging
import os
import socket
import threading
import time
from pathlib import Path
from .evaluation import evaluate, EvaluationError
from .artifacts import create_attempt_dir, atomic_json, relative_attempt_dir, write_legacy_aliases
from .settings import Settings, load_catalog
from .store import Store
from .telemetry import GpuSampler

logger = logging.getLogger("robotics_ai_ops.worker")


class LeaseHeartbeat:
    def __init__(self, store, job_id, worker_id, lease_s, attempt=None):
        self.store = store
        self.job_id = job_id
        self.worker_id = worker_id
        self.lease_s = lease_s
        self.attempt = attempt
        self.stop_event = threading.Event()
        self.thread = None
        self.lost = False

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        return self

    def _run(self):
        while not self.stop_event.wait(max(.25, self.lease_s/3)):
            try:
                if not self.store.heartbeat(self.job_id, self.worker_id, self.lease_s, attempt=self.attempt):
                    self.lost = True
                    break
            except Exception:
                logger.exception("Heartbeat failed for %s", self.job_id)
                self.lost = True
                break

    def stop(self):
        self.stop_event.set()
        if self.thread:
            self.thread.join(timeout=5)


def run_once(store: Store, catalog: dict, settings: Settings, worker_id: str) -> bool:
    job = store.acquire(worker_id, settings.lease_s)
    if job is None:
        return False
    # Every claim uses a private, unique directory. A stale worker cannot
    # overwrite an active attempt or any previously committed artifact.
    job_dir = create_attempt_dir(settings.artifact_root, job["id"], job["attempts"])
    heartbeat = LeaseHeartbeat(store, job["id"], worker_id, settings.lease_s,
                               attempt=job["attempts"]).start()
    sampler = GpuSampler(job_dir / "gpu_telemetry.csv", settings.telemetry_interval_s).start()
    logger.info("job_started %s", json.dumps({"job":job["id"],"kind":job["kind"],"attempt":job["attempts"]}))
    error = None
    result = None
    retryable = False
    try:
        started = time.monotonic()
        result = evaluate(job, catalog, job_dir)
        result["job_duration_s"] = round(time.monotonic()-started, 4)
    except EvaluationError as exc:
        error = str(exc)
    except (OSError, TimeoutError) as exc:
        error = str(exc)
        retryable = True
    except Exception as exc:
        logger.exception("Unhandled evaluator failure")
        error = f"{type(exc).__name__}: {exc}"
    finally:
        telemetry = sampler.stop()
        heartbeat.stop()
    try:
        if heartbeat.lost:
            # Never write an outcome after losing ownership of a leased job.
            logger.error("Lost ownership of job %s, refusing to finalize", job["id"])
            return True
        if error is not None:
            store.fail(job["id"], worker_id, error, retryable=retryable, attempt=job["attempts"])
            logger.error("job_failed %s", json.dumps({"job":job["id"],"error":error[:200]}))
        else:
            result["telemetry"] = telemetry
            result["artifact_dir"] = relative_attempt_dir(
                settings.artifact_root, job_dir, job["id"])
            result["artifact_attempt"] = job["attempts"]
            # Prepare immutable attempt data first, then atomically publish its
            # pointer and succeeded state together in the SQLite transaction.
            atomic_json(job_dir / "result.json", result)
            store.complete(job["id"], worker_id, result, attempt=job["attempts"])
            # Backward compatible copies only; committed_artifact_dir() is the
            # authoritative lookup and works even if this process crashes here.
            try:
                write_legacy_aliases(settings.artifact_root, job["id"], job_dir)
            except OSError:
                logger.exception("Compatibility alias failed; DB result is valid")
            logger.info("job_succeeded %s attempt=%s", job["id"], job["attempts"])
    except Exception:
        logger.exception("Unable to finalize job %s", job["id"])
        raise
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description="Durable robotics evaluation worker")
    parser.add_argument("--once", action="store_true", help="Process at most one available job")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = Settings.from_env()
    store = Store(settings.db_path)
    catalog = load_catalog(settings.catalog_path)
    worker_id = f"{socket.gethostname()}:{os.getpid()}"
    logger.info("worker_online %s", worker_id)
    while True:
        claimed = run_once(store, catalog, settings, worker_id)
        if args.once:
            break
        if not claimed:
            time.sleep(settings.poll_s)


if __name__ == "__main__":
    main()
