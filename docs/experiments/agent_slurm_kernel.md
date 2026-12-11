# Local LLM investigation, single node Slurm, and CUDA kernel experiment

## Existing Research Assistant GPU agent integration

The preferred incident investigation provider reuses `research-assistant` through a local authenticated bridge. See [docs/agent/reuse_gpu_agent.md](docs/agent/reuse_gpu_agent.md) for two-repository setup, credentials, Docker connectivity tests, and existing-incident acceptance. If `ROBOTOPS_AGENT_BRIDGE_URL` is set, the API uses that bridge instead of direct Ollama inference. The bridge can request read-only GPU telemetry or process information, but all candidate changes still pass the existing deterministic policy and operator approval.

---



This update is for the existing Robotics AI Operations Platform. It adds three opt in features. The deterministic job queue, existing incident classifier, operator approval, and artifact verifier remain authoritative. Do not treat these features as a production autonomous agent or a GPU cluster.

## 1. Local LLM investigator with a strict approval boundary

The API has two new endpoints:

* `POST /v1/incidents/{incident_id}/investigate`: send a limited incident excerpt and allowlisted parameters to a locally configured Ollama model using a structured response schema. The agent chooses only `workers_zero`, `halve_batch`, or `investigate_only`. A deterministic policy independently checks the recorded error and incident class; only a matching, eligible recommendation calls the existing remediation **proposal** method. The response includes a durable investigation ID, disposition, and optional plan ID.
* `GET /v1/incidents/{incident_id}/investigations`: retrieve the persisted investigation history.

The LLM **never** approves or executes changes, accepts free form commands, or writes new workload parameters. Approval remains `POST /v1/remediations/{plan_id}/approve` with the distinct operator key. The approved replacement is executed by the existing worker. Verification remains `POST /v1/remediations/{plan_id}/verify`.

The payload is reduced to incident code, job kind, a short error excerpt and four allowed parameters. It is still operational data: use a local Ollama endpoint and do not send secrets or private workspaces to untrusted models. Ollama must be running and the selected local model must already be installed. For a containerized API, `host.docker.internal` may be reachable on Docker Desktop if Ollama is configured to accept that connection. Test connectivity first; do not make Ollama publicly available merely to connect Docker.

In `.env`, add the existing local model's exact name and the URL reachable **from the API container**:

```dotenv
ROBOTOPS_LLM_MODEL=qwen3:4b
ROBOTOPS_LLM_URL=http://host.docker.internal:11434
```

The model name above is illustrative. Use `ollama list` to see which model you actually have. The API reads these values on start, so recreate only the API if the `.env` values have changed:

```powershell
$compose = @('-f','compose.integration.yaml','-f','compose.gpu.yaml','-f','compose.ops.yaml')
if (Test-Path .\compose.shmtest.yaml) { $compose += @('-f','compose.shmtest.yaml') }
docker compose @compose up -d --no-deps --force-recreate api
$env:ROBOTOPS_API_KEY = ((Get-Content .env | Where-Object { $_ -like 'ROBOTOPS_API_KEY=*' }) -split '=', 2)[1]
$headers = @{'X-API-Key'=$env:ROBOTOPS_API_KEY}
$incidentId = '2d1887a4297618d4db9e7ae3'
$investigation = Invoke-RestMethod -Method Post -Headers $headers -Uri "http://127.0.0.1:8000/v1/incidents/$incidentId/investigate"
$investigation | Select-Object id, recommendation, disposition, plan_id, rationale | Format-List
```

The recorded incident above already has a `VERIFIED` remediation. For that incident, a valid recommendation returns `EXISTING_PLAN_VERIFIED`, **not** a fresh approval. To demonstrate a new complete approval cycle, use a *new* real eligible failure and check the proposed parameters before approval. An LLM mismatch returns `REJECTED_POLICY_MISMATCH`. `investigate_only` returns `NO_ACTION`. Neither submits a job.

For a **new** proposed plan, use your existing operator approval endpoint, then poll candidate status and run verification. The existing `docs/operations/shared_memory_remediation.md` documents that procedure. The LLM recommendation is not proof of root cause and does not change the allowed remediation set.

## 2. Optional single node CPU Slurm launcher

This demonstrates actual Slurm scheduling of a **CPU dataset audit**, not GPU Slurm scheduling. Slurm runs inside one self contained Linux container with MUNGE authentication, a controller and one execution node. No Slurm port is published. The configuration reports a conservative virtual two CPU, 512 MiB node, which is not an enforceable memory limit. Do not use this configuration for untrusted workloads or multiuser access.

The Slurm worker and regular Docker worker both claim from the same SQLite queue. **Stop the regular worker first** and ensure there is no active job before submitting a Slurm demonstration job.

```powershell
$compose = @('-f','compose.integration.yaml','-f','compose.slurm.yaml')
docker compose @compose stop worker
docker compose @compose up -d --build slurm
docker compose @compose exec -T slurm sinfo
$env:ROBOTOPS_API_KEY = ((Get-Content .env | Where-Object { $_ -like 'ROBOTOPS_API_KEY=*' }) -split '=', 2)[1]
$job = python -m robotics_ai_ops.client submit --dataset demo_cones | ConvertFrom-Json
# Submit only when exactly one CPU audit job is queued and no job is running.
docker compose @compose exec -T -u robotops slurm python -m robotics_ai_ops.slurm_launcher --job-id $job.id
docker compose @compose exec -T slurm squeue
python -m robotics_ai_ops.client status $job.id
```

The `sbatch` command submits a bounded `robotops-worker --once` job. Slurm decides when to launch that one shot worker. SQLite still decides which available job is claimed, so the launcher requires exactly one queued CPU audit job and no running jobs. For this demonstration, wait for the candidate to reach a terminal state and check the events. If the Slurm node starts in DOWN state, inspect `docker compose @compose logs slurm` and run `scontrol show node` before attempting a job; do not claim a working Slurm scheduler until `sinfo`, `sbatch` and an actual completion have succeeded.

After the demonstration:

```powershell
docker compose @compose stop slurm
docker compose @compose up -d --no-deps worker
```

No existing database or artifacts are deleted. This experimental launcher does not use Slurm GPU GRES, cgroups, remote hosts, or per job GPU admission control.

## 3. Fused Triton kernel demonstration

The optional GPU experiment implements a fused operator `relu(a * b + c)` in one Triton kernel and compares it with a three operation PyTorch expression. It checks numerical correctness across short, irregular and full length vectors *before* timing. The benchmark warms both implementations and uses the median of multiple Triton benchmark runs. It is not part of the production YOLO inference path.

Use the existing Linux CUDA GPU worker image because Triton is not generally supported in an ordinary native Windows PyTorch virtual environment. Ensure CUDA is visible in the container before attempting this:

```powershell
$compose = @('-f','compose.integration.yaml','-f','compose.gpu.yaml')
docker compose @compose run --rm --no-deps worker python -c "import torch,triton; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0),triton.__version__)"
docker compose @compose run --rm --no-deps worker python -m robotics_ai_ops.kernel_demo bench --size 1048576 --repeats 5
```

For the optional CUDA pytest acceptance test, run a disposable container as root to install pytest only in that temporary container, and mount the tests as read only. The production worker image and its running service remain unchanged:

```powershell
$compose = @('-f','compose.integration.yaml','-f','compose.gpu.yaml')
docker compose @compose run --rm --no-deps --user root -e ROBOTOPS_TEST_GPU=1 -v "${PWD}/tests:/workspace/tests:ro" worker sh -lc "python -m pip install --no-cache-dir pytest && python -m pytest tests/test_kernel_gpu.py -q"
```

To capture two comparable reports from the same GPU, with no unrelated workloads:

```powershell
New-Item -ItemType Directory -Force .\reports | Out-Null
docker compose @compose run --rm --no-deps worker python -m robotics_ai_ops.kernel_demo bench --size 1048576 --repeats 5 > .\reports\kernel_baseline.json
# Repeat this experiment after changing or rebuilding the kernel.
docker compose @compose run --rm --no-deps worker python -m robotics_ai_ops.kernel_demo bench --size 1048576 --repeats 5 > .\reports\kernel_current.json
```

To establish a reproducible performance regression baseline on the same GPU, capture two reports from comparable conditions. The CLI `check` subcommand compares them and returns failure status if measured Triton latency regresses by more than the chosen fraction:

```powershell
python -m robotics_ai_ops.kernel_demo check --baseline .\reports\kernel_baseline.json --current .\reports\kernel_current.json --max-regression 0.25
```

Both files must be valid JSON benchmark reports produced by `bench`. The check rejects a change of GPU model, dtype, vector size, operation or report schema. It does not impose a universal speedup claim; measurements on different machines are not comparable without calibration. The default 25 percent threshold is exploratory and should be tightened only after repeated, stable measurements.

## Tests and scope

Run `python -m pytest -q` for deterministic LLM policy, API, Slurm submission validation, GPU report comparison and existing application tests. All these tests run without Ollama, Docker, Slurm, or CUDA, using fakes where necessary. Live Ollama execution, actual Slurm scheduling and the Triton GPU kernel require the user to run their respective acceptance commands on the supported workstation. Preserve `.env` outside Git and keep the API localhost only.

