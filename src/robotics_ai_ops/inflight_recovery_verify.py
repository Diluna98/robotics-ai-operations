"""Check isolated partial outputs and authoritative publication after recovery."""
import argparse
import re

from .artifacts import committed_artifact_dir
from .settings import Settings
from .store import Store


def verify(job_id: str, store: Store, artifact_root):
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise ValueError("Invalid job ID")
    job = store.get(job_id)
    if not job or job["status"] != "succeeded":
        raise AssertionError("Recovered job has not succeeded")
    if job["attempts"] != 2 or job["result"].get("artifact_attempt") != 2:
        raise AssertionError("Expected attempt 2 to be published")
    first = list((artifact_root / job_id / "attempts").glob("attempt-0001-*/inflight_fault_marker.json"))
    if len(first) != 1:
        raise AssertionError("Expected one private interrupted attempt marker")
    import json
    marker = json.loads(first[0].read_text(encoding="utf-8"))
    if marker.get("job_id") != job_id or marker.get("attempt") != 1 or marker.get("completed_validation_batches") != 3:
        raise AssertionError("First attempt marker does not establish mid validation interruption")
    committed = committed_artifact_dir(job, artifact_root)
    if committed == first[0].parent or not (committed / "result.json").is_file():
        raise AssertionError("Committed result is missing or points to the failed attempt")
    if (committed / "inflight_fault_marker.json").exists():
        raise AssertionError("Failed attempt marker leaked into committed results")
    return {"job_id": job_id, "attempts": 2, "private_partial_attempt": first[0].parent.name,
            "committed_attempt": committed.name, "status": "PASS"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job_id")
    args = parser.parse_args()
    settings = Settings.from_env()
    import json
    print(json.dumps(verify(args.job_id, Store(settings.db_path), settings.artifact_root), indent=2))


if __name__ == "__main__":
    main()
