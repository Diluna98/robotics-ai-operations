"""One-command real HTTP smoke test against separate API and worker processes."""
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path


def _call(url, secret, body=None):
    method = "POST" if body is not None else "GET"
    req = urllib.request.Request(url,method=method, data=json.dumps(body).encode() if body else None,
                                 headers={"X-API-Key": secret,"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=5) as response:
        return json.load(response)


def main():
    root = Path.cwd()
    catalog = root / "config" / "catalog.json"
    if not catalog.is_file():
        raise SystemExit("Run from the downloaded robotics_ai_ops_v1 project root")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    secret = secrets.token_urlsafe(24)
    with tempfile.TemporaryDirectory(prefix="robotops_demo_") as state:
        env = os.environ.copy()
        env.update({"ROBOTOPS_API_KEY": secret, "ROBOTOPS_CATALOG":str(catalog),
                    "ROBOTOPS_DB":str(Path(state)/"jobs.sqlite3"),
                    "ROBOTOPS_ARTIFACTS":str(Path(state)/"artifacts")})
        log = Path(state) / "api.log"
        with log.open("w", encoding="utf-8") as api_log:
            server=subprocess.Popen([sys.executable,"-m","uvicorn","robotics_ai_ops.asgi:app",
                                     "--host","127.0.0.1","--port",str(port)],
                                    env=env,stdout=api_log,stderr=subprocess.STDOUT)
            try:
                base=f"http://127.0.0.1:{port}"
                for _ in range(50):
                    if server.poll() is not None:
                        raise RuntimeError("API process exited; see local API logs")
                    try:
                        with urllib.request.urlopen(base+"/healthz",timeout=1) as response:
                            if response.status==200:
                                break
                    except (OSError,urllib.error.URLError):
                        time.sleep(.1)
                else:
                    raise RuntimeError("API did not start")
                job = _call(base+"/v1/jobs",secret,
                    {"kind":"dataset_audit","dataset_id":"demo_cones"})
                print(f"HTTP API accepted job {job['id']}, status={job['status']}")
                subprocess.run([sys.executable,"-m","robotics_ai_ops.worker","--once"],
                               check=True,env=env,timeout=30)
                finished=_call(base+f"/v1/jobs/{job['id']}",secret)
                print(f"Worker finished job status={finished['status']}")
                if finished["status"]!="succeeded":
                    raise RuntimeError(f"Job failed: {finished['error']}")
                data=finished["result"]
                print(json.dumps({"validation_images":data["validation_images"],
                                  "valid_boxes":data["valid_boxes"],
                                  "invalid_label_lines":data["invalid_label_lines"],
                                  "passed":data["passed"]},indent=2))
                print("PASS: HTTP API, SQLite job queue, separate worker, real annotation audit, results")
            finally:
                server.terminate()
                try:
                    server.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


if __name__ == "__main__":
    main()
