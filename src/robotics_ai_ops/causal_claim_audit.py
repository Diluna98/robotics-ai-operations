"""Conservative, read-only audit of causal assertions in grounded agent reports.

This is a finite-scope evidence checker, NOT a natural-language theorem prover.
A field citation verifies a recorded value, not any causal conclusion nearby.
The audit never submits jobs, changes remediation state, or calls the LLM.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from collections import Counter

from .grounded_investigation import retrieve_grounding

AUDIT_VERSION = "causal_claim_audit_v5_2"
CATEGORIES = (
    "observed", "supported_hypothesis", "insufficient_evidence",
    "contradicted", "unsupported_comparison",
)
_RUN_REF = re.compile(r"\b(?:run|job|plan):[a-fA-F0-9]{24,64}\b")
_COMPARISON = re.compile(
    r"\b(?:improv\w*|degrad\w*|drop(?:ped|ping|s)?|lower|higher|increas\w*|"
    r"decreas\w*|worse|better|regress\w*|outperform\w*|same|unchanged|"
    r"no\s+(?:effect|impact)|does\s+not\s+affect|do\s+not\s+affect|"
    r"not\s+affect|consistent)\b", re.I,
)
_ENERGY = re.compile(r"\b(?:energy|energetic|joules?|watt[ -]?hours?|power\s+consumption|\bwh\b)\b", re.I)
_METRIC = re.compile(r"\b(?:mAP50(?:_95)?|accuracy|precision|recall|latency|"
                     r"performance|throughput|speed|utilization)\b", re.I)
_CAUSAL = re.compile(r"\b(?:caused?\s+by|due\s+to|leads?\s+to|result(?:s|ed)?\s+in|"
                    r"proves?|demonstrates?|responsible\s+for)\b", re.I)
_UNCERTAIN = re.compile(r"\b(?:may|might|could|possibly|possible|likely|plausible|suggests?|"
                       r"hypothes[ei]s|hypothesi[sz]e|suspected|potential(?:ly)?|compatible|consistent)\b", re.I)
_STRONG_CAPACITY = re.compile(
    r"\b(?:batch(?:\s+size)?\s*(?:of|at|=|is)?\s*32\b.{0,100}"
    r"(?:exceeds?\s+(?:(?:gpu|device|shared)\s+)?memory\s+capacity|cannot\s+(?:run|succeed))|"
    r"(?:exceeds?\s+(?:(?:gpu|device|shared)\s+)?memory\s+capacity).{0,80}\bbatch(?:\s+size)?\s*32\b)", re.I,
)
_WORKERS_EFFECT = re.compile(
    r"\bworker(?:\s+count|s|\s+number)?\b.{0,100}\b(?:does\s+not\s+affect|"
    r"do\s+not\s+affect|no\s+effect|no\s+impact|unchanged|same|consistent)\b", re.I,
)
_OOM_ERROR = re.compile(r"\b(?:cuda\s+out\s+of\s+memory|outofmemoryerror|"
                       r"gpu\s+oom)\b", re.I)
_SHARED_MEMORY = re.compile(r"(?:\bshared[ -]?memory\b|/dev/shm\b)", re.I)
_DIRECT_BUS = re.compile(r"\b(?:dataloader|worker)\b.{0,100}\bbus\s+error\b", re.I)
_PLAN_CONFIRMED = re.compile(r"\b(?:verified|successful)\s+(?:recovery|remediation|plan)\b", re.I)
_NO_PLAN = re.compile(r"\b(?:no|without|never\s+(?:had|received))\s+(?:prior\s+|previous\s+)?"
                      r"(?:remediation|recovery|verified\s+plan)\b", re.I)
_NUMERIC_BATCH = re.compile(r"\bbatch(?:\s+size)?\s*(?:=|:|is|of)\s*(\d+)\b", re.I)
_METRIC_VALUE = re.compile(r"\bmap50\s*(?:=|:|is|of)\s*(0?\.\d+)\b", re.I)


def _reference_index(verified_facts):
    facts = {}
    for fact in verified_facts:
        if isinstance(fact, dict) and isinstance(fact.get("citation"), str):
            facts[fact["citation"]] = fact.get("value")
    return facts


def _candidate_citations(text, facts):
    names = {m.group(0).lower() for m in _RUN_REF.finditer(text)}
    return sorted(c for c in facts if c.split("#", 1)[0].lower() in names)[:8]


def _verified_success_at_batch(job, plan, batch):
    """Only a verified recovery with a matching batch/image/device supports this."""
    if not isinstance(plan, dict) or plan.get("state") != "VERIFIED":
        return False
    candidate = plan.get("candidate_parameters") or {}
    source = job.get("parameters") or {}
    return (candidate.get("batch") == batch and
            candidate.get("imgsz") == source.get("imgsz") and
            candidate.get("device") == source.get("device"))


_SPLIT_ASSERTIONS = re.compile(r"\s*(?:;|\b(?:and|but|while|whereas)\b)\s*", re.I)


def _audit_record_fact(text, *, job, plan, facts, label):
    """Verify a small vocabulary of *atomic* statements against one record.

    This is not semantic entailment. A metric and a success status must come
    from the same MLflow run; similarly, a candidate parameter must come from
    the plan identified by the report. An absent field never confirms a claim.
    """
    t = text.strip().rstrip(".").strip()
    if not t:
        return None

    def verdict(category, code, reason, refs):
        return {"label": label, "claim": text[:600], "classification": category,
                "code": code, "reason": reason, "evidence_refs": refs}

    # Bounded natural-language forms describing an exact original or candidate
    # request parameter. Use fullmatches so additional unverified causal clauses
    # cannot be laundered into a recorded fact.
    m = re.fullmatch(
        r"(?:the\s+)?(?P<who>original\s+job|stored\s+candidate|verified\s+replacement)\s+"
        r"(?:(?:requested|used|had)\s+(?P<early>\d+)\s+(?:pixel\s+images?|pixels?)|"
        r"(?:requested|used|had|retained)\s+(?:an?\s+)?"
        r"(?:(?:image\s+size|imgsz)(?:\s+of|\s*=|\s*:)?\s*(?P<img>\d+)|"
        r"batch\s+size(?:\s+of|\s*=|\s*:)?\s*(?P<batch>\d+)))",
        t, re.I)
    if m:
        who = m.group("who").lower()
        original = who == "original job"
        record = job if original else plan
        if not isinstance(record, dict) or not record.get("id"):
            return None
        if not original and who == "verified replacement" and (
            record.get("state") != "VERIFIED" or not record.get("candidate_job_id")
        ):
            return None
        # When claim says 'retained' it asserts equality of both records.
        retained = "retained" in t.lower()
        if retained and (original or not isinstance(job.get("parameters"), dict)):
            return None
        params = record.get("parameters") if original else record.get("candidate_parameters")
        if not isinstance(params, dict):
            return None
        field = "batch" if m.group("batch") else "imgsz"
        stated = int(m.group("batch") or m.group("img") or m.group("early"))
        actual = params.get(field)
        if type(actual) is not int:
            return None
        # 'retained' means both candidate and original carry this setting.
        retained_matches = (not retained or job["parameters"].get(field) == actual)
        matches = stated == actual and retained_matches
        prefix = "job" if original else "plan"
        attr = "parameters" if original else "candidate_parameters"
        refs = [f"{prefix}:{record['id']}#{attr}.{field}"]
        if retained:
            if not job.get("id") or type(job["parameters"].get(field)) is not int:
                return None
            refs.append(f"job:{job['id']}#parameters.{field}")
        if not original and who == "verified replacement":
            refs.extend([f"plan:{record['id']}#state", f"plan:{record['id']}#candidate_job_id"])
        return verdict("observed" if matches else "contradicted",
                       "RECORDED_REQUEST_PARAMETER" if matches else "REQUEST_PARAMETER_CONFLICT",
                       "The asserted parameter is compared with its identified stored record. "
                       "A retained value must also match the original job.", refs)

    # These are assertions about the specific source job supplied to the audit.
    m = re.fullmatch(r"(?:the\s+)?(?:saved|recorded|original)\s+job\s+status\s+"
                     r"(?:was|is|=|:)\s+(failed|succeeded|queued|running)", t, re.I)
    if m and job.get("id") and job.get("status"):
        matches = m.group(1).lower() == str(job["status"]).lower()
        return verdict("observed" if matches else "contradicted",
                       "RECORDED_JOB_STATUS" if matches else "JOB_STATUS_CONFLICT",
                       "The claim is checked against the stored job status.",
                       [f"job:{job['id']}#status"])

    if re.fullmatch(r"(?:a\s+)?successful\s+replacement\s+job\s+is\s+stored", t, re.I):
        if plan and plan.get("id") and plan.get("state") == "VERIFIED" and plan.get("candidate_job_id"):
            return verdict("observed", "VERIFIED_REPLACEMENT_RECORDED",
                           "A verified plan references a successful candidate job; this does not prove root cause.",
                           [f"plan:{plan['id']}#state", f"plan:{plan['id']}#candidate_job_id"])
        return None

    m = re.fullmatch(r"(?:the\s+)?(?:verified\s+)?candidate\s+(?:used|had)\s+"
                     r"workers\s*(?:=|:|of)?\s*(\d+)", t, re.I)
    if m and plan and plan.get("id") and isinstance(plan.get("candidate_parameters"), dict):
        actual = plan["candidate_parameters"].get("workers")
        if type(actual) is int:
            matches = int(m.group(1)) == actual
            return verdict("observed" if matches else "contradicted",
                           "RECORDED_CANDIDATE_WORKERS" if matches else "CANDIDATE_WORKERS_CONFLICT",
                           "Candidate workers checked against the stored remediation plan.",
                           [f"plan:{plan['id']}#candidate_parameters.workers"])

    # An existential historical run assertion requires both metric and terminal
    # success *from the same run*, not unrelated independently verified fields.
    m = re.fullmatch(r"(?:the\s+)?recorded\s+peak\s+GPU\s+memory\s+(?:was|is)\s+"
                     r"(\d+(?:\.\d+)?)\s+MiB\s+for\s+one\s+successful\s+run", t, re.I)
    if m:
        target = float(m.group(1))
        for k, v in facts.items():
            if not k.startswith("run:") or not k.endswith("#metrics.gpu_memory_peak_mib"):
                continue
            run = k.split("#", 1)[0]
            status = facts.get(run + "#status")
            if status == "FINISHED" and type(v) in (float, int) and abs(float(v) - target) < 1e-6:
                return verdict("observed", "SAME_RUN_PEAK_AND_SUCCESS",
                               "Peak memory and successful run status belong to the same recorded MLflow run.",
                               [k, run + "#status"])
        return None

    # The explicit run identifier is an essential part of a metric assertion.
    m = re.fullmatch(r"(?:recorded\s+)?mAP50\s*(?:=|:|is|of)\s*"
                     r"(0?\.\d+)\s+in\s+(run:[a-f0-9]{24,64})", t, re.I)
    if m:
        key = m.group(2).lower() + "#metrics.map50"
        value = facts.get(key)
        if type(value) not in (int, float):
            return None
        display = m.group(1)
        precision = len(display.split(".", 1)[1])
        matches = round(float(value), precision) == float(display)
        return verdict("observed" if matches else "contradicted",
                       "RECORDED_RUN_METRIC" if matches else "RUN_METRIC_CONFLICT",
                       "The exact run ID and metric value are checked at the stated precision.", [key])
    return None


def _audit_compound(text, *, job, plan, verified_facts, label):
    """Never promote a multi-part claim merely because one clause is true."""
    parts = [x.strip().strip("., ") for x in _SPLIT_ASSERTIONS.split(text.strip()) if x.strip("., ")]
    if len(parts) < 2:
        return None
    if len(parts) > 5:
        return {"label": label, "claim": text[:600], "classification": "insufficient_evidence",
                "code": "COMPOUND_CLAIM_TOO_COMPLEX",
                "reason": "Split this compound claim into independently testable statements.",
                "evidence_refs": []}
    sub = [audit_claim(part, job=job, plan=plan, verified_facts=verified_facts,
                       label=f"{label}.part[{i}]") for i, part in enumerate(parts)]
    priority = ("contradicted", "unsupported_comparison", "insufficient_evidence",
                "supported_hypothesis", "observed")
    category = next(c for c in priority if any(x["classification"] == c for x in sub))
    refs = sorted(set(r for x in sub for r in x.get("evidence_refs", [])))
    return {"label": label, "claim": text[:600], "classification": category,
            "code": "COMPOUND_ASSERTIONS_REVIEWED",
            "reason": "Individual clauses are classified separately; the most review-critical classification applies.",
            "evidence_refs": refs,
            "subclaims": sub}


def audit_claim(text, *, job, plan, verified_facts, label):
    """Review a single assertion. Unknown claims remain unverified, never auto-approved.

    Classification is deliberately conservative, using only explicit patterns.
    It does not infer a root cause from a successful mitigation or MLflow status.
    """
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Claim text required")
    if not isinstance(verified_facts, list):
        raise ValueError("Verified facts must be a list")
    if len(text) > 600:
        raise ValueError("Claim exceeds supported length; split it into atomic assertions")
    excerpt = text[:600]
    compound = _audit_compound(excerpt, job=job, plan=plan,
                               verified_facts=verified_facts, label=label)
    if compound is not None:
        return compound
    facts = _reference_index(verified_facts)
    atomic = _audit_record_fact(excerpt, job=job, plan=plan, facts=facts, label=label)
    if atomic is not None:
        return atomic
    supporting_refs = _candidate_citations(excerpt, facts)
    error = str(job.get("error") or "")
    is_bus = bool(_DIRECT_BUS.search(error))
    has_plan = isinstance(plan, dict) and plan.get("state") == "VERIFIED"
    code = "INSUFFICIENT_SOURCE_SUPPORT"
    category = "insufficient_evidence"
    reason = "Matching field citations alone do not verify this natural language or causal assertion."

    if has_plan and _NO_PLAN.search(excerpt):
        category, code = "contradicted", "VERIFIED_REMEDIATION_EXISTS"
        reason = "A verified remediation is stored for this incident; the claim denies prior recovery."
    elif (_STRONG_CAPACITY.search(excerpt) and
          _verified_success_at_batch(job, plan, 32)):
        category, code = "contradicted", "SUCCESSFUL_SAME_BATCH_CONFIGURATION"
        reason = ("A verified replacement used batch 32 and the same image size and device. "
                  "Batch 32 alone is not a demonstrated universal capacity limit.")
    elif is_bus and _OOM_ERROR.search(excerpt) and re.search(
            r"(?:error|exception|failure)\s+(?:was|is|reported|shows|indicates)\s+.{0,45}"
            r"(?:cuda\s+out\s+of\s+memory|gpu\s+oom)", excerpt, re.I):
        category, code = "contradicted", "WRONG_RECORDED_EXCEPTION_TYPE"
        reason = "The recorded failure is a DataLoader bus error, not a reported CUDA out of memory exception."
    elif _WORKERS_EFFECT.search(excerpt):
        category, code = "unsupported_comparison", "WORKER_EFFECT_NOT_ESTABLISHED"
        reason = ("Matching or similar metrics cannot establish that worker count has no effect; "
                  "a controlled contrast and variability estimates are missing.")
    elif (_ENERGY.search(excerpt) and (_COMPARISON.search(excerpt) or
          re.search(r"\b(?:more|less)\s+energy(?:\s+efficien\w*)?\b", excerpt, re.I))):
        category, code = "unsupported_comparison", "ENERGY_COMPARISON_NOT_ESTABLISHED"
        reason = ("An energy efficiency change needs an energy metric measured under comparable "
                  "conditions and a same-task baseline. GPU memory and power snapshots alone "
                  "do not establish energy per workload; no controlled comparison is verified.")
    elif _METRIC.search(excerpt) and _COMPARISON.search(excerpt):
        category, code = "unsupported_comparison", "METRIC_COMPARISON_NOT_ESTABLISHED"
        reason = ("The cited fields do not demonstrate a controlled metric comparison with "
                  "matching workload, model, dataset, and measurement conditions.")
    elif (is_bus and re.search(r"\b(?:gpu|cuda|vram)\s+memory\b", excerpt, re.I)
          and _CAUSAL.search(excerpt)):
        category, code = "insufficient_evidence", "VRAM_AND_SHARED_MEMORY_DISTINCT"
        reason = ("A DataLoader bus error supports investigating shared memory. "
                  "GPU memory telemetry does not establish a CUDA memory failure or its cause.")
    elif (is_bus and has_plan and
          (plan.get("candidate_parameters") or {}).get("workers") == 0 and
          bool(plan.get("candidate_job_id")) and
          re.search(r"\b(?:reducing|removing|disabling)\s+(?:the\s+)?(?:dataloader\s+)?worker(?:\s+processes|s)?\b", excerpt, re.I) and
          re.search(r"\b(?:might|may|could|plausibly|possible|potentially|suggests?)\b", excerpt, re.I) and
          re.search(r"\b(?:candidate|replacement|recovery)\b", excerpt, re.I) and
          not re.search(r"\b(?:proves?|establishes?|confirmed|definitiv(?:e|ely)|certainly)\b", excerpt, re.I)):
        category, code = "supported_hypothesis", "PLAUSIBLE_WORKER_SUBPROCESS_MECHANISM"
        reason = ("The recorded bus error and a verified workers=0 candidate are consistent "
                  "with removing DataLoader subprocesses as a mitigation; the original worker "
                  "count and the causal mechanism are not independently established.")
    elif (_SHARED_MEMORY.search(excerpt) and _UNCERTAIN.search(excerpt) and is_bus
          and not re.search(r"\b(?:proves?|establishes?|confirmed|definitiv(?:e|ely)|certainly)\b", excerpt, re.I)) :
        category, code = "supported_hypothesis", "PLAUSIBLE_SHARED_MEMORY_PRESSURE"
        reason = ("The DataLoader bus error is consistent with shared memory pressure, "
                  "but historical shared memory measurements or controlled isolation are unavailable.")
    elif _CAUSAL.search(excerpt):
        category, code = "insufficient_evidence", "CAUSAL_LINK_NOT_ESTABLISHED"
        reason = "The cited observations do not independently establish a causal mechanism."
    elif _DIRECT_BUS.search(excerpt) and is_bus and not _CAUSAL.search(excerpt):
        category, code = "observed", "ERROR_MATCHES_RECORDED_LOG"
        reason = "The recorded job error explicitly contains a DataLoader worker bus error."
    elif _PLAN_CONFIRMED.search(excerpt) and has_plan and not _CAUSAL.search(excerpt):
        category, code = "observed", "VERIFIED_PLAN_RECORDED"
        reason = "The remediation ledger records a verified candidate execution, not causal proof."
    else:
        numeric = _NUMERIC_BATCH.search(excerpt)
        atomic_batch = re.fullmatch(
            r"(?:the\s+)?(?:original\s+|failed\s+|recorded\s+|requested\s+)?"
            r"(?:job\s+)?batch(?:\s+size)?\s*(?:=|:|is|of)\s*\d+\.?",
            excerpt.strip(), re.I)
        if numeric and atomic_batch and int(numeric.group(1)) == (job.get("parameters") or {}).get("batch"):
            category, code = "observed", "RECORDED_BATCH_VALUE"
            reason = "The stated batch size matches the original job parameters."
        else:
            metric = _METRIC_VALUE.search(excerpt)
            atomic_metric = re.fullmatch(
                r"(?:recorded\s+)?map50\s*(?:=|:|is|of)\s*0?\.\d+"
                r"(?:\s+in\s+run:[a-f0-9]{24,64})?\.?",
                excerpt.strip(), re.I)
            if metric and atomic_metric and "run:" not in excerpt.lower() and any(
                key.endswith("#metrics.map50") and type(value) in (int, float)
                and round(float(value), len(metric.group(1).split(".")[1])) == float(metric.group(1))
                for key, value in facts.items()):
                category, code = "observed", "RECORDED_METRIC_VALUE"
                reason = "The stated metric matches an available recorded value, not a performance effect."
    if not supporting_refs and category in {"observed", "supported_hypothesis"}:
        # Job error and remediation plan are direct server-side sources even if
        # the small model did not include these fields among its eight citations.
        if category == "observed" and code == "ERROR_MATCHES_RECORDED_LOG":
            supporting_refs = [f"job:{job['id']}#error"]
        elif has_plan and code == "VERIFIED_PLAN_RECORDED":
            supporting_refs = [f"plan:{plan['id']}#state"]
        elif code == "RECORDED_BATCH_VALUE":
            supporting_refs = [f"job:{job['id']}#parameters.batch"]
        elif code == "PLAUSIBLE_WORKER_SUBPROCESS_MECHANISM":
            supporting_refs = [f"job:{job['id']}#error",
                               f"plan:{plan['id']}#state",
                               f"plan:{plan['id']}#candidate_parameters.workers"]
        elif code == "PLAUSIBLE_SHARED_MEMORY_PRESSURE":
            supporting_refs = [f"job:{job['id']}#error"]
    return {"label": label, "claim": excerpt, "classification": category,
            "code": code, "reason": reason, "evidence_refs": supporting_refs}


def compute_causal_audit(report, grounding, job, plan):
    """Audits summary and every cause and support. Does not trust model-assigned labels."""
    if not isinstance(report, dict) or not isinstance(grounding, dict):
        raise ValueError("Missing grounded report")
    facts = grounding.get("verified_facts")
    if not isinstance(facts, list):
        raise ValueError("Grounded evidence facts missing")
    entries = [audit_claim(report.get("summary", ""), job=job, plan=plan,
                           verified_facts=facts, label="summary")]
    hypotheses = report.get("hypotheses")
    if not isinstance(hypotheses, list) or not 1 <= len(hypotheses) <= 3:
        raise ValueError("Invalid hypothesis list")
    for i, hypothesis in enumerate(hypotheses):
        if not isinstance(hypothesis, dict):
            raise ValueError("Invalid hypothesis entry")
        for field in ("cause", "support"):
            entries.append(audit_claim(hypothesis.get(field, ""), job=job, plan=plan,
                                       verified_facts=facts, label=f"hypotheses[{i}].{field}"))
    counts = Counter(item["classification"] for item in entries)
    flags = sum(counts.get(c, 0) for c in ("contradicted", "unsupported_comparison", "insufficient_evidence"))
    return {"version": AUDIT_VERSION, "report_id": report["id"],
            "summary": {"total": len(entries), "counts": {c: counts.get(c, 0) for c in CATEGORIES},
                        "needs_review": flags > 0},
            "claims": entries,
            "limitations": ("This conservative lexical audit identifies selected contradictions and missing "
                            "comparisons. It cannot certify arbitrary causal claims; unrecognized claims "
                            "remain insufficiently supported.")}


def _ensure_table(db):
    db.execute("""CREATE TABLE IF NOT EXISTS agentic_causal_audits_v1 (
        report_id TEXT PRIMARY KEY, created_at REAL NOT NULL, evidence_hash TEXT NOT NULL,
        audit_json TEXT NOT NULL)""")


def retrieve_causal_audit(ledger, report_id):
    with ledger.connect() as db:
        _ensure_table(db)
        row = db.execute("SELECT audit_json FROM agentic_causal_audits_v1 WHERE report_id=?",
                         (report_id,)).fetchone()
    return json.loads(row["audit_json"]) if row else None


def audit_existing_grounded_report(*, report_id, ledger, store, remediations):
    """Reaudit a previously stored v4 report without contacting Ollama or MLflow."""
    report = ledger.report(report_id)
    grounding_record = retrieve_grounding(ledger, report_id) if report else None
    if not report or not grounding_record:
        raise ValueError("Grounded report not found")
    job = store.get(report["job_id"])
    if not job:
        raise ValueError("Original job not found")
    plan = remediations.get(report["existing_plan_id"]) if report.get("existing_plan_id") else None
    audit = compute_causal_audit(report, grounding_record["grounding"], job, plan)
    source = json.dumps({"report": report, "grounding": grounding_record["grounding"],
                         "job": job, "plan": plan}, sort_keys=True, default=str)
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    with ledger.connect() as db:
        _ensure_table(db)
        db.execute("""INSERT INTO agentic_causal_audits_v1
            (report_id,created_at,evidence_hash,audit_json) VALUES(?,?,?,?)
            ON CONFLICT(report_id) DO UPDATE SET evidence_hash=excluded.evidence_hash,
            audit_json=excluded.audit_json""",
            (report_id, time.time(), digest, json.dumps(audit, sort_keys=True)))
        db.commit()
    return audit
