from robotics_ai_ops.store import Store


def test_api_rejects_missing_key(client):
    assert client.get("/v1/jobs").status_code == 401
    assert client.get("/v1/catalog", headers={"X-API-Key":"wrong"}).status_code == 401
    assert client.get("/healthz").status_code == 200


def test_catalog_only_exposes_ids(client, auth):
    resp = client.get("/v1/catalog", headers=auth)
    assert resp.status_code == 200
    assert resp.json() == {"datasets":["lab"], "models":[]}


def test_submit_get_and_persist(client, auth, sandbox):
    result = client.post("/v1/jobs", headers=auth,
       json={"kind":"dataset_audit", "dataset_id":"lab"})
    assert result.status_code == 201, result.text
    job = result.json()
    assert job["status"] == "queued"
    assert job["attempts"] == 0
    assert client.get("/v1/jobs/" + job["id"], headers=auth).json()["status"] == "queued"
    assert Store(sandbox[0].db_path).get(job["id"])["kind"] == "dataset_audit"
    assert len(client.get("/v1/jobs", headers=auth).json()["jobs"]) == 1
    assert client.get(f"/v1/jobs/{job['id']}/result", headers=auth).status_code == 409
    assert [x["event"] for x in client.get(f"/v1/jobs/{job['id']}/events", headers=auth).json()["events"]] == ["submitted"]


def test_catalog_rejects_untrusted_paths(client, auth):
    assert client.post("/v1/jobs",headers=auth,json={"kind":"dataset_audit","dataset_id":"../../etc"}).status_code == 422
    assert client.post("/v1/jobs",headers=auth,json={"kind":"dataset_audit","dataset_id":"other"}).status_code == 422
    assert client.post("/v1/jobs",headers=auth,json={"kind":"dataset_audit","dataset_id":"lab","evil_path":"/tmp"}).status_code == 422
    assert client.post("/v1/jobs",headers=auth,json={"kind":"yolo_val","dataset_id":"lab"}).status_code == 422
    assert client.post("/v1/jobs",headers=auth,json={"kind":"yolo_val","dataset_id":"lab","model_id":"unregistered"}).status_code == 422


def test_job_not_found(client, auth):
    assert client.get("/v1/jobs/doesnotexist", headers=auth).status_code == 404


def test_idempotent_submission_and_conflict(client, auth):
    body={"kind":"dataset_audit","dataset_id":"lab"}
    headers={**auth,"Idempotency-Key":"unique_request_0001"}
    a=client.post("/v1/jobs",json=body,headers=headers)
    b=client.post("/v1/jobs",json=body,headers=headers)
    assert a.status_code==b.status_code==201
    assert a.json()["id"]==b.json()["id"]
    assert len(client.get("/v1/jobs",headers=auth).json()["jobs"])==1
    body["batch"]=5
    assert client.post("/v1/jobs",json=body,headers=headers).status_code==409


def test_prometheus_job_counts(client, auth):
    assert client.get("/metrics").status_code==401
    data=client.get("/metrics",headers=auth)
    assert data.status_code==200
    assert 'robotops_jobs{status="queued"} 0' in data.text
    client.post("/v1/jobs",json={"kind":"dataset_audit","dataset_id":"lab"},headers=auth)
    assert 'robotops_jobs{status="queued"} 1' in client.get("/metrics",headers=auth).text
