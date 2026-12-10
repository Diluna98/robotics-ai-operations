"""Frozen provisional evaluation set: schema tests, not fitted benchmark targets."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from robotics_ai_ops.audit_benchmark import evaluate_corpus, validate_dataset
from robotics_ai_ops.causal_claim_audit import CATEGORIES, AUDIT_VERSION

ROOT = Path(__file__).resolve().parents[1] / "benchmarks"


def test_frozen_corpus_separates_inspected_development_and_new_provisional_claims():
    p = validate_dataset(json.loads((ROOT / "causal_claims_v3.json").read_text(encoding="utf-8")))
    assert p["dataset_version"] == "causal_claims_v3"
    assert len(p["items"]) == 105
    assert Counter(row["split"] for row in p["items"]) == {"calibration": 75, "holdout": 30}
    assert Counter(row["gold"] for row in p["items"] if row["split"] == "holdout") == dict.fromkeys(CATEGORIES, 6)
    assert all(row["id"].startswith("v3_frozen_") for row in p["items"] if row["split"] == "holdout")
    assert all(row["id"].startswith(("claim_", "v2_new_")) for row in p["items"] if row["split"] == "calibration")
    assert p["author"] == "assistant_provisional_annotations_not_independently_reviewed"


def test_frozen_corpus_has_evaluable_output_but_no_accuracy_assumption():
    p = json.loads((ROOT / "causal_claims_v3.json").read_text(encoding="utf-8"))
    r = evaluate_corpus(p, split="holdout")
    assert r["benchmark_version"] == "audit_eval_v3"
    assert r["audit_version"] == AUDIT_VERSION
    assert r["multiclass"]["total"] == 30
    assert len(r["predictions"]) == 30
    assert isinstance(r["dataset_sha256"], str) and len(r["dataset_sha256"]) == 64
    assert 0 <= r["multiclass"]["accuracy"] <= 1
    assert r["limitations"]


def test_version2_corpus_remains_supported():
    p = json.loads((ROOT / "causal_claims_v2.json").read_text(encoding="utf-8"))
    r = evaluate_corpus(p, split="holdout")
    assert r["benchmark_version"] == "audit_eval_v2"
    assert r["multiclass"]["total"] == 25
