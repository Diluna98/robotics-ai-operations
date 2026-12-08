"""Authenticated HTTP API. The API never executes GPU jobs in its process."""
import os
import hmac
from typing import Literal
from fastapi import FastAPI, Depends, Header, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator
from .settings import Settings, load_catalog
from .store import Store
from .ops_diagnostics import IncidentLedger
from .remediation import RemediationLedger, RemediationError


class RemediationApproval(BaseModel):
    model_config = ConfigDict(extra="forbid")
    acknowledge: Literal[True]


class JobRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["dataset_audit", "yolo_val"]
    dataset_id: str = Field(pattern=r"^[a-zA-Z0-9_]{1,60}$")
    model_id: str | None = Field(default=None, pattern=r"^[a-zA-Z0-9_]{1,60}$")
    imgsz: Literal[320, 640, 960, 1280] = 640
    batch: int = Field(default=4, ge=1, le=32)
    device: Literal["cpu", "0"] = "cpu"
    # Optional: preserving omission keeps the old Ultralytics default for
    # previously submitted requests and stored jobs.
    workers: int | None = Field(default=None, ge=0, le=8)

    @model_validator(mode="after")
    def validate_request(self):
        if self.kind == "yolo_val" and not self.model_id:
            raise ValueError("yolo_val requires a model_id")
        if self.kind == "dataset_audit" and self.model_id:
            raise ValueError("dataset_audit does not use a model")
        return self


def create_app(settings: Settings | None = None):
    settings = settings or Settings.from_env()
    if len(settings.api_key) < 16:
        raise ValueError("ROBOTOPS_API_KEY must contain at least 16 characters")
    store = Store(settings.db_path)
    incidents = IncidentLedger(settings.db_path.with_name("incidents.sqlite3"))
    remediations = RemediationLedger(settings.db_path.with_name("remediations.sqlite3"))
    catalog = load_catalog(settings.catalog_path)
    app = FastAPI(title="Robotics AI Operations Platform", version="0.1.0")
    app.state.store = store
    app.state.settings = settings

    def authorize(x_api_key: str | None = Header(default=None)):
        if not x_api_key or not hmac.compare_digest(x_api_key, settings.api_key):
            raise HTTPException(401, detail="Invalid API key")

    def authorize_operator(x_operator_key: str | None = Header(default=None)):
        configured = os.environ.get("ROBOTOPS_OPERATOR_KEY", "")
        if len(configured) < 24 or configured == settings.api_key:
            raise HTTPException(503, detail="Separate operator approval key is not configured")
        if not x_operator_key or not hmac.compare_digest(x_operator_key, configured):
            raise HTTPException(403, detail="Operator approval required")

    @app.get("/healthz", include_in_schema=False)
    def health():
        return {"status": "ok"}

    @app.get("/readyz", include_in_schema=False)
    def ready():
        try:
            store.counts()
            return {"status":"ready"}
        except Exception:
            raise HTTPException(503, detail="Database unavailable")

    @app.get("/metrics", dependencies=[Depends(authorize)], include_in_schema=False)
    def prometheus_metrics():
        counts = store.counts()
        lines = ["# HELP robotops_jobs Current number of jobs by state",
                 "# TYPE robotops_jobs gauge"]
        for status, count in counts.items():
            lines.append(f'robotops_jobs{{status="{status}"}} {count}')
        return Response("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4")

    @app.get("/v1/catalog", dependencies=[Depends(authorize)])
    def catalog_list():
        # Never expose trusted filesystem paths to API clients.
        return {"datasets": list(catalog["datasets"]), "models": list(catalog["models"])}

    @app.post("/v1/jobs", status_code=201, dependencies=[Depends(authorize)])
    def submit(request: JobRequest, idempotency_key: str | None = Header(default=None, alias="Idempotency-Key")):
        if request.dataset_id not in catalog["datasets"]:
            raise HTTPException(422, detail="Unknown dataset ID")
        if request.kind == "yolo_val" and request.model_id not in catalog["models"]:
            raise HTTPException(422, detail="Unknown model ID")
        if idempotency_key and (len(idempotency_key) > 128 or
                                not all(c.isascii() and (c.isalnum() or c in "_.:") for c in idempotency_key)):
            raise HTTPException(422, detail="Invalid Idempotency-Key")
        try:
            return store.submit(
                kind=request.kind, dataset_id=request.dataset_id, model_id=request.model_id,
                parameters={**{"imgsz":request.imgsz, "batch":request.batch, "device":request.device},
                            **({"workers": request.workers} if request.workers is not None else {})},
                request_key=idempotency_key,
            )
        except ValueError as exc:
            raise HTTPException(409, detail=str(exc)) from exc

    @app.get("/v1/jobs", dependencies=[Depends(authorize)])
    def jobs(limit: int = Query(default=50, ge=1, le=100)):
        return {"jobs": store.list(limit)}

    @app.get("/v1/jobs/{job_id}", dependencies=[Depends(authorize)])
    def job_detail(job_id: str):
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, detail="Job not found")
        return job

    @app.get("/v1/jobs/{job_id}/events", dependencies=[Depends(authorize)])
    def job_events(job_id: str):
        if store.get(job_id) is None:
            raise HTTPException(404, detail="Job not found")
        return {"events": store.events(job_id)}

    @app.get("/v1/jobs/{job_id}/result", dependencies=[Depends(authorize)])
    def job_result(job_id: str):
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, detail="Job not found")
        if job["status"] != "succeeded":
            raise HTTPException(409, detail=f"Job is {job['status']}")
        return job["result"]

    @app.get("/v1/incidents", dependencies=[Depends(authorize)])
    def incident_list(state: Literal["open", "resolved"] | None = None,
                      limit: int = Query(default=100, ge=1, le=1000)):
        return {"incidents": incidents.list(limit=limit, state=state),
                "note": "Diagnostic classifications are hypotheses; remediation requires operator review."}

    @app.get("/v1/incidents/{incident_id}", dependencies=[Depends(authorize)])
    def incident_detail(incident_id: str):
        incident = incidents.get(incident_id)
        if incident is None:
            raise HTTPException(404, detail="Incident not found")
        return incident

    @app.get("/v1/remediations", dependencies=[Depends(authorize)])
    def remediation_list(limit: int = Query(default=50, ge=1, le=100)):
        return {"plans": remediations.list(limit=limit)}

    @app.post("/v1/incidents/{incident_id}/remediation", status_code=201,
              dependencies=[Depends(authorize)])
    def remediation_propose(incident_id: str):
        try:
            return remediations.propose(incident_id, incidents, store, catalog)
        except RemediationError as exc:
            raise HTTPException(409, detail=str(exc)) from exc

    @app.get("/v1/remediations/{plan_id}", dependencies=[Depends(authorize)])
    def remediation_detail(plan_id: str):
        plan = remediations.get(plan_id)
        if plan is None:
            raise HTTPException(404, detail="Remediation plan not found")
        return plan

    @app.post("/v1/remediations/{plan_id}/approve",
              dependencies=[Depends(authorize), Depends(authorize_operator)])
    def remediation_approve(plan_id: str, approval: RemediationApproval):
        if remediations.get(plan_id) is None:
            raise HTTPException(404, detail="Remediation plan not found")
        try:
            return remediations.approve(plan_id, store, catalog, acknowledge=approval.acknowledge)
        except RemediationError as exc:
            raise HTTPException(409, detail=str(exc)) from exc

    @app.post("/v1/remediations/{plan_id}/verify", dependencies=[Depends(authorize)])
    def remediation_verify(plan_id: str):
        if remediations.get(plan_id) is None:
            raise HTTPException(404, detail="Remediation plan not found")
        return remediations.verify(plan_id, store, settings.artifact_root)

    @app.get("/v1/metrics", dependencies=[Depends(authorize)])
    def metrics():
        return {"counts": store.counts(), "scope": "Single node queue status"}

    return app


# Lazy ASGI export: API key configuration is validated during startup.
# Call with 'uvicorn robotics_ai_ops.asgi:app' rather than importing a global app.
