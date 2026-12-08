"""Private execution attempts with durable, fenced publication through the job DB.

Only a succeeded job's result.artifact_dir is a public artifact reference.
Directories for crashed/stale attempts are deliberately retained for debugging,
but consumers must never inspect or publish them as job output.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import uuid
from pathlib import Path


_ATTEMPT_NAME = re.compile(r"attempt-[0-9]{4,}-[0-9a-f]{32}\Z")


def create_attempt_dir(artifact_root: Path, job_id: str, attempt: int) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise ValueError("Invalid job ID for artifact storage")
    if attempt < 1:
        raise ValueError("Attempt must be positive")
    directory = Path(artifact_root) / job_id / "attempts" / f"attempt-{attempt:04d}-{uuid.uuid4().hex}"
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def atomic_json(path: Path, value: dict) -> None:
    """Publish one complete file by replacing a temporary sibling."""
    path = Path(path)
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temp.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def relative_attempt_dir(artifact_root: Path, attempt_dir: Path, job_id: str) -> str:
    base = (Path(artifact_root) / job_id).resolve()
    current = attempt_dir.resolve()
    relative = current.relative_to(base)
    if len(relative.parts) != 2 or relative.parts[0] != "attempts" or not _ATTEMPT_NAME.fullmatch(relative.parts[1]):
        raise ValueError("Not an isolated attempt directory")
    return relative.as_posix()


def committed_artifact_dir(job: dict, artifact_root: Path) -> Path:
    """Resolve only the directory named by the authoritative succeeded job result.

    Previous jobs without a pointer retain the original layout.
    """
    base = (Path(artifact_root) / job["id"]).resolve()
    result = job.get("result") or {}
    relative = result.get("artifact_dir")
    if relative is None:
        return base
    if job.get("status") != "succeeded":
        raise ValueError("Uncommitted artifacts must not be exported")
    pieces = Path(relative).parts
    if len(pieces) != 2 or pieces[0] != "attempts" or not _ATTEMPT_NAME.fullmatch(pieces[1]):
        raise ValueError("Invalid committed artifact path")
    path = (base / relative).resolve()
    if not path.is_relative_to(base):
        raise ValueError("Committed artifacts escape their job root")
    if not path.is_dir():
        raise FileNotFoundError(f"Committed artifact directory missing: {relative}")
    return path


def write_legacy_aliases(artifact_root: Path, job_id: str, attempt_dir: Path) -> None:
    """Optional convenience copies after DB commit. Not authoritative artifacts.

    An interrupted copy is harmless. The DB pointer remains authoritative.
    """
    base = Path(artifact_root) / job_id
    for name in ("result.json", "gpu_telemetry.csv"):
        source = attempt_dir / name
        if source.is_file():
            target = base / name
            temp = base / f".{name}.{uuid.uuid4().hex}.tmp"
            try:
                shutil.copyfile(source, temp)
                os.replace(temp, target)
            finally:
                temp.unlink(missing_ok=True)
