"""CPU only, offline evaluation safety and metrics tests."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from robotics_ai_ops.audit_benchmark import (
    FLAGGED, _classification_scores, _flag_scores, capture_live, evaluate_corpus,
    summarize_versions, validate_dataset,
)


DATA = Path(__file__).resolve().parents[1] / "benchmarks" / "causal_claims_v1.json"
RECORDED = Path(__file__).resolve().parents[1] / "benchmarks" / "recorded_incident_summary.json"


def test_fifty_labels_and_balanced_splits():
    p = validate_dataset(json.loads(DATA.read_text(encoding="utf-8")))
    assert len(p["items"]) == 50
    assert {x["split"] for x in p["items"]} == {"development", "holdout"}
    for label in ("observed", "supported_hypothesis", "insufficient_evidence", "contradicted", "unsupported_comparison"):
        assert sum(x["gold"] == label for x in p["items"]) == 10
        assert sum(x["gold"] == label and x["split"] == "holdout" for x in p["items"]) == 5


def test_offline_results_and_no_llm_import():
    p = json.loads(DATA.read_text(encoding="utf-8"))
    res = evaluate_corpus(p)
    assert len(res["predictions"]) == 50
    assert res["multiclass"]["total"] == 50
    assert res["flagged_binary"]["tp"] + res["flagged_binary"]["fp"] + res["flagged_binary"]["fn"] + res["flagged_binary"]["tn"] == 50
    assert res["annotation_status"].startswith("assistant_")


def test_holdout_isolated():
    p = json.loads(DATA.read_text(encoding="utf-8"))
    result = evaluate_corpus(p, split="holdout")
    assert result["multiclass"]["total"] == 25
    assert all(x["split"] == "holdout" for x in result["predictions"])


def test_reject_duplicate_and_unrecognized_labels():
    p = json.loads(DATA.read_text(encoding="utf-8"))
    p["items"][1]["id"] = p["items"][0]["id"]
    with pytest.raises(ValueError, match="Duplicate"):
        validate_dataset(p)
    p = json.loads(DATA.read_text(encoding="utf-8"))
    p["items"][0]["gold"] = "proven_cause"
    with pytest.raises(ValueError, match="Invalid claim"):
        validate_dataset(p)


def test_precision_recall_false_positive_rate():
    # One false positive and one false negative.
    gold = ["observed", "observed", "contradicted", "unsupported_comparison"]
    pred = ["observed", "insufficient_evidence", "contradicted", "observed"]
    metrics = _flag_scores(gold, pred)
    assert metrics == {"tp": 1, "fp": 1, "fn": 1, "tn": 1,
                       "precision": 0.5, "recall": 0.5, "false_positive_rate": 0.5, "f1": 0.5}
    m = _classification_scores(gold, pred)
    assert m["accuracy"] == 0.5


def test_empty_metrics_are_null_not_fabricated():
    result = _flag_scores(["observed"], ["observed"])
    assert result["precision"] is None
    assert result["recall"] is None
    assert result["false_positive_rate"] == 0


def test_recorded_capture_does_not_invent_token_or_latency():
    rec = json.loads(RECORDED.read_text(encoding="utf-8"))
    summary = summarize_versions(rec)
    assert [r["version"] for r in summary["rows"]] == ["v3", "v4", "v5"]
    assert [r["experiments_proposed"] for r in summary["rows"]] == [3, 0, 0]
    assert all(r["tokens"] is None and r["latency_ms"] is None for r in summary["rows"])
    assert summary["rows"][2]["audit_flagged"] == 7


def test_refuses_remote_url_before_any_http():
    with pytest.raises(ValueError, match="loopback"):
        capture_live(incident_id="2d1887a4297618d4db9e7ae3",
                     api_url="https://example.com", key="a" * 32)


def test_live_capture_reuses_v4_report_and_does_not_resend_llm_for_v5(monkeypatch):
    from robotics_ai_ops import audit_benchmark as benchmark
    urls = []
    def fake_request(url, token, timeout_s=240):
        urls.append(url)
        if "agentic-investigate" in url:
            return {"id":"a"*24,"disposition":"EXISTING_PLAN_VERIFIED", "tool_trace":[{"tool":"a"}], "experiments":[]}, 1234
        if "grounded-investigate" in url:
            return {"id":"b"*24,"disposition":"EXISTING_PLAN_VERIFIED", "tool_trace":[{"tool":"a"},{"tool":"b"}],
                    "experiments":[],"decision":"no_further_experiment", "grounding":{"verified_facts":[1,2]}}, 2000
        return {"summary":{"total":7,"counts":{"insufficient_evidence":1,"unsupported_comparison":6}}}, 80
    monkeypatch.setattr(benchmark, "_request_json", fake_request)
    capture = capture_live(incident_id="2d1887a4297618d4db9e7ae3",
                           api_url="http://127.0.0.1:8000", key="x"*32)
    assert len(urls) == 3
    assert urls[-1].endswith("/v1/agentic-grounding/" + "b"*24 + "/audit")
    assert capture["versions"]["v5"]["latency_ms"] == 2080
    assert capture["versions"]["v5"]["tool_calls"] == 2
    assert capture["versions"]["v5"]["audit_flagged"] == 7
    assert capture["versions"]["v5"]["tokens"] is None
