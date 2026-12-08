"""CLI client using only stdlib for submission and polling."""
import argparse
import json
import os
import sys
import urllib.error
import urllib.request


def request(method, path, body=None):
    host = os.environ.get("ROBOTOPS_URL", "http://127.0.0.1:8000").rstrip("/")
    key = os.environ.get("ROBOTOPS_API_KEY", "")
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(host+path, data=data, method=method,
                                 headers={"X-API-Key":key, "Content-Type":"application/json"})
    with urllib.request.urlopen(req, timeout=15) as result:
        return json.load(result)


def main(argv=None):
    p = argparse.ArgumentParser(description="Robotics AI Ops job client")
    sub = p.add_subparsers(dest="command", required=True)
    submit = sub.add_parser("submit")
    submit.add_argument("--dataset", required=True)
    submit.add_argument("--kind", choices=("dataset_audit", "yolo_val"), default="dataset_audit")
    submit.add_argument("--model")
    submit.add_argument("--device", default="cpu", choices=("cpu", "0"))
    submit.add_argument("--batch", type=int, default=4)
    submit.add_argument("--imgsz", type=int, default=640)
    submit.add_argument("--workers", type=int, default=None)
    status = sub.add_parser("status")
    status.add_argument("job_id")
    sub.add_parser("list")
    args = p.parse_args(argv)
    try:
        if args.command == "submit":
            body = {"kind":args.kind,"dataset_id":args.dataset,"device":args.device,
                    "batch":args.batch, "imgsz":args.imgsz}
            if args.workers is not None:
                body["workers"] = args.workers
            if args.model:
                body["model_id"] = args.model
            result = request("POST", "/v1/jobs", body)
        elif args.command == "status":
            result = request("GET", f"/v1/jobs/{args.job_id}")
        else:
            result = request("GET", "/v1/jobs")
        print(json.dumps(result, indent=2))
    except urllib.error.HTTPError as error:
        print(f"HTTP {error.code}: {error.read().decode()}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
