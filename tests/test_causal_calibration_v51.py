"""Calibrated atomic claims and previously inspected examples; no new holdout cases."""
from __future__ import annotations

from robotics_ai_ops.causal_claim_audit import audit_claim, AUDIT_VERSION

JOB = "a" * 32
PLAN = "b" * 24
RUN_OK = "4e65974be82149fb8e2629823f83fceb"
RUN_OTHER = "c" * 32


def context():
    job = {"id": JOB, "status": "failed", "error": "DataLoader worker (pid 223) killed by signal: Bus error",
           "parameters": {"batch": 32, "device": "0", "imgsz": 960}}
    plan = {"id": PLAN, "state": "VERIFIED", "candidate_job_id": "d" * 32,
            "candidate_parameters": {"batch": 32, "device": "0", "imgsz": 960, "workers": 0}}
    facts = [{"citation": f"run:{RUN_OK}#metrics.gpu_memory_peak_mib", "value": 5636.0},
             {"citation": f"run:{RUN_OK}#status", "value": "FINISHED"},
             {"citation": f"run:{RUN_OK}#metrics.map50", "value": 0.6458562045492222},
             {"citation": f"run:{RUN_OTHER}#status", "value": "FAILED"}]
    return job, plan, facts


def classify(text, *, plan_override=None, fact_override=None):
    j, p, f = context()
    return audit_claim(text, job=j, plan=p if plan_override is None else plan_override,
                       verified_facts=f if fact_override is None else fact_override, label="fixture")


def test_version_is_explicit():
    assert AUDIT_VERSION.startswith("causal_claim_audit_v5_")


def test_job_status_observed_and_conflicting_value():
    assert classify("The saved job status was failed.")["classification"] == "observed"
    assert classify("The saved job status was succeeded.")["classification"] == "contradicted"


def test_previous_verified_candidate_is_direct_record_fact():
    assert classify("A successful replacement job is stored.")["classification"] == "observed"
    result = classify("The candidate used workers=0.")
    assert result["classification"] == "observed"
    assert result["evidence_refs"] == [f"plan:{PLAN}#candidate_parameters.workers"]
    assert classify("The candidate used workers=8.")["classification"] == "contradicted"


def test_peak_memory_claim_requires_success_in_same_run():
    text = "The recorded peak GPU memory was 5636 MiB for one successful run."
    assert classify(text)["classification"] == "observed"
    _, _, facts = context()
    facts = [f for f in facts if not f["citation"].endswith("#status") or f["citation"].startswith(f"run:{RUN_OTHER}")]
    assert classify(text, fact_override=facts)["classification"] != "observed"


def test_run_specific_metric_matches_exact_run_not_other_runs():
    assert classify(f"map50=0.645856 in run:{RUN_OK}")["classification"] == "observed"
    assert classify(f"map50=0.645856 in run:{RUN_OTHER}")["classification"] != "observed"
    assert classify(f"map50=0.123456 in run:{RUN_OK}")["classification"] == "contradicted"


def test_cautious_hypotheses_include_dev_shm_and_plausible_language():
    for text in ["Inadequate /dev/shm headroom is a plausible explanation for the bus error.",
                 "Shared memory pressure remains a working hypothesis.",
                 "It is possible that /dev/shm pressure contributed to the DataLoader failure."]:
        r = classify(text)
        assert r["classification"] == "supported_hypothesis", (text, r)


def test_causal_certainty_not_laundered_by_uncertainty_word():
    r = classify("It might be possible but proves that /dev/shm was the root cause.")
    assert r["classification"] != "supported_hypothesis"


def test_compound_claim_splits_and_cannot_hide_unsupported_cause():
    r = classify("The saved job status was failed and a hidden power defect caused the failure.")
    assert r["classification"] != "observed"
    assert len(r["subclaims"]) == 2
    assert r["subclaims"][0]["classification"] == "observed"


def test_missing_original_status_is_not_accepted():
    j, p, f = context()
    j.pop("status")
    r = audit_claim("The saved job status was failed", job=j, plan=p, verified_facts=f, label="x")
    assert r["classification"] != "observed"
