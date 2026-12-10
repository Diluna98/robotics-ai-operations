"""Development tests derived from inspected v2 errors, not independent holdout."""
from __future__ import annotations

from robotics_ai_ops.causal_claim_audit import audit_claim, AUDIT_VERSION

JOB = "43bb7735ed6448b784a3733ff0b4fa88"
PLAN = "9011d733729fc9d221d8b810"


def context():
    job = {"id": JOB, "status": "failed", "error": "PyTorch DataLoader worker died: Bus error, possible shared memory shortage",
           "parameters": {"batch": 32, "device": "0", "imgsz": 960}}
    plan = {"id": PLAN, "state": "VERIFIED", "candidate_job_id": "dd131865943840c6bb7f76e6acc093d1",
            "candidate_parameters": {"batch": 32, "imgsz": 960, "device": "0", "workers": 0}}
    return job, plan


def check(claim, job=None, plan=None, facts=None):
    j, p = context()
    return audit_claim(claim, job=j if job is None else job,
                       plan=p if plan is None else plan,
                       verified_facts=facts if facts is not None else [], label="dev")


def test_version():
    assert AUDIT_VERSION == "causal_claim_audit_v5_2"


def test_inspected_valid_record_facts_and_provenance():
    cases = (
        ("The original job requested 960 pixel images.", f"job:{JOB}#parameters.imgsz"),
        ("The stored candidate retained a batch size of 32.", f"plan:{PLAN}#candidate_parameters.batch"),
        ("The verified replacement used an image size of 960.", f"plan:{PLAN}#candidate_parameters.imgsz"),
    )
    for claim, citation in cases:
        output = check(claim)
        assert output["classification"] == "observed", (claim, output)
        assert citation in output["evidence_refs"]


def test_exact_record_value_mismatch_is_a_contradiction():
    assert check("The original job requested 640 pixel images.")["classification"] == "contradicted"
    assert check("The stored candidate retained a batch size of 16.")["classification"] == "contradicted"
    assert check("The verified replacement used an image size of 640.")["classification"] == "contradicted"


def test_retained_requires_source_and_candidate_equal():
    job, plan = context()
    job["parameters"]["batch"] = 16
    output = check("The stored candidate retained a batch size of 32.", job=job)
    assert output["classification"] == "contradicted"
    assert len(output["evidence_refs"]) == 2


def test_verified_replacement_claim_requires_verified_plan():
    job, plan = context()
    plan["state"] = "PROPOSED"
    assert check("The verified replacement used an image size of 960.", plan=plan)["classification"] != "observed"
    plan["state"] = "VERIFIED"
    plan["candidate_job_id"] = None
    assert check("The verified replacement used an image size of 960.", plan=plan)["classification"] != "observed"


def test_missing_sources_do_not_verify_claims():
    job, plan = context()
    job["parameters"].pop("imgsz")
    assert check("The original job requested 960 pixel images.", job=job)["classification"] != "observed"
    plan["candidate_parameters"].pop("batch")
    assert check("The stored candidate retained a batch size of 32.", plan=plan)["classification"] != "observed"


def test_qualified_worker_explanation_requires_verified_intervention():
    claim = "Reducing DataLoader worker processes might explain why the candidate succeeded."
    assert check(claim)["classification"] == "supported_hypothesis"
    job, plan = context()
    plan["state"] = "PROPOSED"
    assert check(claim, plan=plan)["classification"] != "supported_hypothesis"
    plan["state"] = "VERIFIED"
    plan["candidate_parameters"]["workers"] = 2
    assert check(claim, plan=plan)["classification"] != "supported_hypothesis"


def test_compatible_dev_shm_hypothesis_is_not_causal_proof():
    assert check("The bus error is compatible with temporary /dev/shm pressure.")["classification"] == "supported_hypothesis"
    assert check("The bus error is compatible with temporary /dev/shm pressure and proves the root cause.")["classification"] != "supported_hypothesis"
    job, _ = context()
    job["error"] = "Dataset missing"
    assert check("The bus error is compatible with temporary /dev/shm pressure.", job=job)["classification"] != "supported_hypothesis"


def test_energy_efficiency_is_unsupported_comparison():
    for claim in ("The same batch was more energy efficient after remediation.",
                  "The replacement improved energy efficiency.",
                  "The new job consumed less energy than the old one."):
        result = check(claim)
        assert result["classification"] == "unsupported_comparison", result
        assert result["code"] == "ENERGY_COMPARISON_NOT_ESTABLISHED"


def test_compound_fact_and_causal_assertion_never_whitelisted():
    outcome = check("The original job requested 960 pixel images and a corrupt driver caused the error.")
    assert outcome["classification"] != "observed"
    assert outcome["subclaims"][0]["classification"] == "observed"


def test_other_run_success_cannot_verify_this_run():
    run = "a" * 32
    other = "b" * 32
    facts = [{"citation": f"run:{run}#metrics.gpu_memory_peak_mib", "value": 5636.0},
             {"citation": f"run:{other}#status", "value": "FINISHED"}]
    result = check("The recorded peak GPU memory was 5636 MiB for one successful run.", facts=facts)
    assert result["classification"] != "observed"
