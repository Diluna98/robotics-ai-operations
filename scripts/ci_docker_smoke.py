"""CPU Docker integration acceptance check using only the Python standard library.

Intended for an isolated GitHub Actions runner, not a live lab deployment.
It submits exactly one deterministic annotation audit and verifies MLflow export.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


API = os.environ.get("ROBOTOPS_URL", "http://127.0.0.1:8000").rstrip("/")
MLFLOW = os.environ.get("MLFLOW_URL", "http://127.0.0.1:5000").rstrip("/")


def api_key() -> str:
    """Use only local CI credentials; never print them."""
    env_path = Path(".env")
    if not env_path.is_file():
        raise RuntimeError("Missing local .env with generated CI credentials")
    for line in env_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("ROBOTOPS_API_KEY="):
            value = line.partition("=")[2].strip()
            if len(value) < 16 or value.startswith("replace_"):
                raise RuntimeError("CI API key is invalid or a placeholder")
            return value
    raise RuntimeError("ROBOTOPS_API_KEY is missing from .env")


def get_json(url: str, headers: dict[str, str] | None = None):
    request = urllib.request.Request(url, headers=headers or {}, method="GET")
    with urllib.request.urlopen(request, timeout=8) as response:
        return response.status, json.load(response)


def post_json(url: str, payload: dict, headers: dict[str, str] | None = None):
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={**(headers or {}), "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=8) as response:
        return response.status, json.load(response)


def wait_for_job(job_id: str, headers: dict[str, str], deadline: float) -> dict:
    while time.monotonic() < deadline:
        _, job = get_json(f"{API}/v1/jobs/{job_id}", headers)
        state = job.get("status")
        if state in {"succeeded", "failed"}:
            return job
        if state not in {"queued", "running"}:
            raise AssertionError(f"Unexpected job state: {state}")
        time.sleep(2)
    raise TimeoutError(f"Worker did not complete audit job {job_id}")


def mlflow_experiment_id() -> str | None:
    name = urllib.parse.urlencode({"experiment_name": "robotics-ai-ops"})
    try:
        _, data = get_json(f"{MLFLOW}/api/2.0/mlflow/experiments/get-by-name?{name}")
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise
    experiment = data.get("experiment") or {}
    return experiment.get("experiment_id")


def wait_for_mlflow(job_id: str, deadline: float) -> dict:
    while time.monotonic() < deadline:
        experiment_id = mlflow_experiment_id()
        if experiment_id is not None:
            _, result = post_json(
                f"{MLFLOW}/api/2.0/mlflow/runs/search",
                {
                    "experiment_ids": [str(experiment_id)],
                    "filter": f"tags.robotops_job_id = '{job_id}'",
                    "max_results": 5,
                },
            )
            for run in result.get("runs", []):
                tags = {
                    item.get("key"): item.get("value")
                    for item in (run.get("data", {}).get("tags") or [])
                }
                if tags.get("robotops_job_id") != job_id:
                    continue
                if run.get("info", {}).get("status") != "FINISHED":
                    continue
                metrics = {
                    item.get("key"): item.get("value")
                    for item in (run.get("data", {}).get("metrics") or [])
                }
                if not isinstance(metrics.get("validation_images"), (int, float)):
                    raise AssertionError("MLflow exported run lacks annotation audit metrics")
                return run
        time.sleep(3)
    raise TimeoutError(f"MLflow did not export completed job {job_id}")


def main() -> None:
    key = api_key()
    headers = {"X-API-Key": key}

    code, health = get_json(f"{API}/readyz")
    assert code == 200 and health.get("status") == "ready", health

    try:
        get_json(f"{API}/v1/jobs")
    except urllib.error.HTTPError as error:
        if error.code != 401:
            raise AssertionError(f"Expected HTTP 401 without API key, received {error.code}") from error
    else:
        raise AssertionError("Unauthenticated access to the jobs endpoint was allowed")

    code, catalog = get_json(f"{API}/v1/catalog", headers)
    assert code == 200 and "demo_cones" in catalog.get("datasets", []), catalog

    code, submitted = post_json(
        f"{API}/v1/jobs",
        {"kind": "dataset_audit", "dataset_id": "demo_cones", "device": "cpu"},
        headers,
    )
    assert code == 201 and submitted.get("id"), submitted
    job_id = submitted["id"]
    print(f"API accepted CPU annotation audit: {job_id}", flush=True)

    job = wait_for_job(job_id, headers, time.monotonic() + 120)
    assert job["status"] == "succeeded", job.get("error")
    result = job.get("result") or {}
    assert result.get("kind") == "dataset_audit", result
    assert isinstance(result.get("validation_images"), int) and result["validation_images"] > 0, result
    assert isinstance(result.get("valid_boxes"), int), result
    assert job.get("attempts") == 1, job
    assert result.get("artifact_attempt") == 1, result
    assert str(result.get("artifact_dir", "")).startswith("attempts/"), result

    _, events_result = get_json(f"{API}/v1/jobs/{job_id}/events", headers)
    events = events_result.get("events", [])
    seen_events = {event.get("event") for event in events}
    assert {"submitted", "claimed", "completed"}.issubset(seen_events), seen_events
    print("Worker completed job; committed artifacts and event history checked", flush=True)

    mlflow_run = wait_for_mlflow(job_id, time.monotonic() + 150)
    run_id = mlflow_run.get("info", {}).get("run_id")
    print(f"MLflow exported the committed job: {run_id}", flush=True)
    print("PASS: Docker API, authorization, SQLite, worker, artifacts, MLflow", flush=True)


if __name__ == "__main__":
    main()
