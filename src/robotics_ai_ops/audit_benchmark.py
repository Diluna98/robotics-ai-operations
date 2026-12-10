"""Offline causal audit evaluation and opt-in same-incident version replay.

Does not import Ollama or MLflow. No credentials in benchmark artifacts.
The labels in the bundled corpus are initial annotations, not expert ground truth.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

from .causal_claim_audit import audit_claim, CATEGORIES, AUDIT_VERSION

FLAGGED = frozenset({"insufficient_evidence", "contradicted", "unsupported_comparison"})


def _safe_div(n, d):
    return round(n / d, 4) if d else None


def validate_dataset(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise ValueError("Invalid benchmark dataset")
    if payload.get("dataset_version") not in {"causal_claims_v1", "causal_claims_v2", "causal_claims_v3"}:
        raise ValueError("Unsupported benchmark dataset version")
    context = payload.get("context") or {}
    if not isinstance(context, dict) or "verified" not in context:
        raise ValueError("Missing benchmark evidence context")
    seen = set()
    for item in payload["items"]:
        if not isinstance(item, dict) or set(item) != {
                "id", "text", "gold", "rationale", "origin", "context", "split"}:
            raise ValueError("Invalid labeled claim")
        if item["id"] in seen or not isinstance(item["id"], str):
            raise ValueError("Duplicate or invalid claim ID")
        seen.add(item["id"])
        if (item["gold"] not in CATEGORIES or item["split"] not in ({"development", "holdout"} if payload["dataset_version"] == "causal_claims_v1" else {"calibration", "holdout"})
                or item["context"] not in context or not isinstance(item["text"], str)
                or not item["text"].strip() or len(item["text"]) > 600
                or not isinstance(item["rationale"], str) or not item["rationale"]):
            raise ValueError("Invalid claim annotation or context")
        c = context[item["context"]]
        if not isinstance(c, dict) or not isinstance(c.get("job"), dict) or not isinstance(c.get("verified_facts"), list):
            raise ValueError("Incomplete benchmark evidence context")
    return payload


def _classification_scores(gold, predicted, labels=CATEGORIES):
    counts = {g: {p: 0 for p in labels} for g in labels}
    for g, p in zip(gold, predicted):
        counts[g][p] += 1
    per_class = {}
    for label in labels:
        tp = counts[label][label]
        fp = sum(counts[g][label] for g in labels if g != label)
        fn = sum(counts[label][p] for p in labels if p != label)
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        per_class[label] = {"support": tp + fn, "tp": tp, "fp": fp, "fn": fn,
                            "precision": precision, "recall": recall,
                            "f1": _safe_div(2 * tp, 2 * tp + fp + fn)}
    f1s = [x["f1"] for x in per_class.values() if x["f1"] is not None]
    correct = sum(g == p for g, p in zip(gold, predicted))
    return {"total": len(gold), "correct": correct, "accuracy": _safe_div(correct, len(gold)),
            "macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else None,
            "per_class": per_class, "confusion": counts}


def _flag_scores(gold, predicted):
    tp = sum(g in FLAGGED and p in FLAGGED for g, p in zip(gold, predicted))
    fp = sum(g not in FLAGGED and p in FLAGGED for g, p in zip(gold, predicted))
    fn = sum(g in FLAGGED and p not in FLAGGED for g, p in zip(gold, predicted))
    tn = sum(g not in FLAGGED and p not in FLAGGED for g, p in zip(gold, predicted))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": _safe_div(tp, tp + fp),
            "recall": _safe_div(tp, tp + fn), "false_positive_rate": _safe_div(fp, fp + tn),
            "f1": _safe_div(2 * tp, 2 * tp + fp + fn)}


def evaluate_corpus(payload, *, split="all"):
    validate_dataset(payload)
    if split not in {"all", "development", "calibration", "holdout"}:
        raise ValueError("Unknown benchmark split")
    items = [i for i in payload["items"] if split == "all" or i["split"] == split]
    predictions = []
    for item in items:
        c = payload["context"][item["context"]]
        result = audit_claim(item["text"], label=item["id"], job=c["job"],
                             plan=c.get("plan"), verified_facts=c["verified_facts"])
        predictions.append({"id": item["id"], "split": item["split"],
                            "origin": item["origin"], "claim": item["text"],
                            "gold": item["gold"], "predicted": result["classification"],
                            "audit_code": result["code"], "correct": result["classification"] == item["gold"],
                            "annotation_rationale": item["rationale"]})
    gold = [r["gold"] for r in predictions]
    pred = [r["predicted"] for r in predictions]
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return {"benchmark_version": ("audit_eval_v3" if payload["dataset_version"] == "causal_claims_v3" else "audit_eval_v2" if payload["dataset_version"] == "causal_claims_v2" else "audit_eval_v1"), "audit_version": AUDIT_VERSION,
            "dataset_version": payload["dataset_version"], "dataset_sha256": digest,
            "annotation_status": payload.get("author", "unknown"), "split": split,
            "multiclass": _classification_scores(gold, pred),
            "flagged_binary": _flag_scores(gold, pred), "predictions": predictions,
            "limitations": ["Labels are initial authored annotations, not independently adjudicated expert truth.",
                            "Historical incident adaptations and synthetic stress tests share one evidence context.",
                            "A flagged claim is not necessarily a wrong claim. Do not equate audit flags with errors."]}


def summarize_versions(capture):
    if not isinstance(capture, dict) or not isinstance(capture.get("versions"), dict):
        raise ValueError("Invalid investigator capture")
    rows = []
    for version in ("v3", "v4", "v5"):
        rec = capture["versions"].get(version, {})
        latency = rec.get("latency_ms")
        calls = rec.get("tool_calls")
        rows.append({"version": version, "report_id": rec.get("report_id"),
                     "disposition": rec.get("disposition"), "decision": rec.get("decision"),
                     "tool_calls": calls, "experiments_proposed": rec.get("experiments_proposed"),
                     "verified_facts": rec.get("verified_facts"), "audit_total": rec.get("audit_total"),
                     "audit_flagged": rec.get("audit_flagged"), "latency_ms": latency,
                     "latency_per_tool_ms": round(latency / calls, 3) if isinstance(latency, (int, float)) and isinstance(calls, int) and calls > 0 else None,
                     "tokens": rec.get("tokens"), "error": rec.get("error")})
    return {"source": capture.get("source"), "incident_id": capture.get("incident_id"),
            "rows": rows, "caveats": [
                "V5 audits the V4 report. Its tool calls and grounding are inherited, not a new independent LLM sample.",
                "Version comparisons on one incident do not establish diagnostic accuracy or generalization.",
                "Tool trace counts represent reported tool calls, not independently verified tool success.",
                "Missing token counts or latency must remain null until instrumented and observed.",
                "V3 and V4 live calls are sequential and can experience different host/GPU load."]}


def _summarize_result(data, *, latency_ms):
    trace = data.get("tool_trace") or []
    if not isinstance(trace, list):
        trace = []
    return {"report_id": data.get("id"), "disposition": data.get("disposition"),
            "decision": data.get("decision"), "tool_calls": len(trace),
            "tool_names": [t.get("tool") for t in trace if isinstance(t, dict)],
            "experiments_proposed": len(data.get("experiments") or []),
            "verified_facts": len((data.get("grounding") or {}).get("verified_facts") or []) if data.get("grounding") else None,
            "audit_total": None, "audit_flagged": None, "latency_ms": latency_ms,
            "tokens": None}


def _request_json(url, token, timeout_s=240):
    req = urllib.request.Request(url, data=b"", method="POST",
                                 headers={"X-API-Key": token, "Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as response:
        obj = json.load(response)
    if not isinstance(obj, dict):
        raise ValueError("Unexpected API response")
    return obj, round(1000 * (time.perf_counter() - start), 3)


def capture_live(*, incident_id, api_url, key, timeout_s=240):
    parsed = urllib.parse.urlsplit(api_url)
    if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"} or parsed.username or parsed.password or parsed.path not in {"", "/"}:
        raise ValueError("Only a loopback HTTP Operations API URL is allowed")
    if not isinstance(key, str) or len(key) < 16:
        raise ValueError("Missing Operations API credential")
    if not isinstance(incident_id, str) or len(incident_id) != 24 or any(ch not in "0123456789abcdef" for ch in incident_id):
        raise ValueError("Invalid incident identifier")
    base = api_url.rstrip("/")
    results = {"source": "Live sequential replay with two LLM calls and one read-only audit; no job submission or operator approval", "incident_id": incident_id,
               "capture_timestamp_utc": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
               "versions": {}}
    routes = [("v3", f"/v1/incidents/{incident_id}/agentic-investigate"),
              ("v4", f"/v1/incidents/{incident_id}/grounded-investigate")]
    for version, path in routes:
        try:
            data, elapsed = _request_json(base + path, key, timeout_s=timeout_s)
            results["versions"][version] = _summarize_result(data, latency_ms=elapsed)
        except urllib.error.HTTPError as error:
            results["versions"][version] = {"error": f"HTTP_{error.code}", "latency_ms": None, "tokens": None}
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as error:
            results["versions"][version] = {"error": type(error).__name__, "latency_ms": None, "tokens": None}
    if "report_id" in results["versions"].get("v4", {}):
        id_ = results["versions"]["v4"]["report_id"]
        if isinstance(id_, str) and len(id_) == 24 and all(ch in "0123456789abcdef" for ch in id_):
            try:
                audit, elapsed = _request_json(base + f"/v1/agentic-grounding/{id_}/audit", key, timeout_s=timeout_s)
                v5 = dict(results["versions"]["v4"])
                v5["audit_total"] = (audit.get("summary") or {}).get("total")
                counts = (audit.get("summary") or {}).get("counts") or {}
                v5["audit_flagged"] = sum(counts.get(c, 0) for c in FLAGGED)
                v5["audit_latency_ms"] = elapsed
                v5["latency_ms"] = round(v5["latency_ms"] + elapsed, 3)
                v5["tokens"] = None  # The public API currently does not expose Ollama usage.
                results["versions"]["v5"] = v5
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError, OSError) as error:
                results["versions"]["v5"] = {"error": f"Audit {type(error).__name__}", "tokens": None, "latency_ms": None}
    else:
        results["versions"]["v5"] = {"error": "V4 report missing; audit not run", "tokens": None, "latency_ms": None}
    return results


def _save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _save_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate the v5 causal audit or capture incident versions")
    sub = parser.add_subparsers(dest="action", required=True)
    ev = sub.add_parser("evaluate", help="Offline labeled claim evaluation")
    ev.add_argument("--dataset", type=Path, default=Path("benchmarks/causal_claims_v3.json"))
    ev.add_argument("--split", choices=["all", "development", "calibration", "holdout"], default="all")
    ev.add_argument("--output", type=Path, default=Path("evaluation_results/causal_claims_v1"))
    cp = sub.add_parser("compare", help="Summarize previously captured version results")
    cp.add_argument("--input", type=Path, default=Path("benchmarks/recorded_incident_summary.json"))
    cp.add_argument("--output", type=Path, default=Path("evaluation_results/recorded_version_comparison"))
    live = sub.add_parser("capture", help="Opt in to sequential live v3 and v4 investigations plus v5 audit")
    live.add_argument("--incident-id", required=True)
    live.add_argument("--api-url", default="http://127.0.0.1:8000")
    live.add_argument("--api-key-env", default="ROBOTOPS_API_KEY")
    live.add_argument("--output", type=Path, default=Path("evaluation_results/live_capture"))
    live.add_argument("--timeout", type=float, default=240)
    live.add_argument("--confirm-live", action="store_true", help="Required: triggers two LLM investigations")
    args = parser.parse_args(argv)
    if args.action == "evaluate":
        payload = json.loads(args.dataset.read_text(encoding="utf-8"))
        output = evaluate_corpus(payload, split=args.split)
        _save_json(args.output / "summary.json", {k: v for k, v in output.items() if k != "predictions"})
        _save_csv(args.output / "predictions.csv", output["predictions"],
                  ["id", "split", "origin", "claim", "gold", "predicted", "audit_code", "correct", "annotation_rationale"])
        print("Offline audit evaluation:", args.output / "summary.json")
        print("Accuracy:", output["multiclass"]["accuracy"], "flag precision:", output["flagged_binary"]["precision"],
              "flag recall:", output["flagged_binary"]["recall"])
    elif args.action == "compare":
        capture = json.loads(args.input.read_text(encoding="utf-8"))
        result = summarize_versions(capture)
        _save_json(args.output / "comparison.json", result)
        _save_csv(args.output / "comparison.csv", result["rows"],
                  ["version", "report_id", "disposition", "decision", "tool_calls", "experiments_proposed",
                   "verified_facts", "audit_total", "audit_flagged", "latency_ms", "latency_per_tool_ms", "tokens", "error"])
        print("Version comparison:", args.output / "comparison.csv")
    elif args.action == "capture":
        if not args.confirm_live:
            parser.error("--confirm-live is required; live replay creates investigation reports and uses Ollama")
        secret = os.environ.get(args.api_key_env, "")
        result = capture_live(incident_id=args.incident_id, api_url=args.api_url, key=secret, timeout_s=args.timeout)
        _save_json(args.output / "capture.json", result)
        result_summary = summarize_versions(result)
        _save_json(args.output / "comparison.json", result_summary)
        _save_csv(args.output / "comparison.csv", result_summary["rows"],
                  ["version", "report_id", "disposition", "decision", "tool_calls", "experiments_proposed",
                   "verified_facts", "audit_total", "audit_flagged", "latency_ms", "latency_per_tool_ms", "tokens", "error"])
        print("Captured live version summaries:", args.output / "comparison.csv")


if __name__ == "__main__":
    main()
