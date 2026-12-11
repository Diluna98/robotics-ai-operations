# Reuse the Research Assistant GPU agent

This integration uses your existing Research Assistant GPU agent as a separately deployed incident investigator. The Operations code keeps its own durable incident ledger and conservative remediation policy. The Research Assistant side is read-only and advisory.

Architecture:

```mermaid
flowchart LR
    A["Ops incident ledger"] --> B["Ops authenticated API"]
    B --> C["Host GPU agent bridge"]
    C --> D["Qwen3 via Ollama"]
    C --> E["Read-only GPU telemetry and process tools"]
    C --> B
    B --> F["Independent remediation policy"]
    F --> G["Operator approval"]
    G --> H["New worker job"]
    H --> I["Artifact and metric verification"]
```

## Before starting

Apply both repository changes, run both Python test suites, and follow `research-assistant/README_INCIDENT_BRIDGE.md` to start the host bridge. Run `ollama list` and use the exact model name from your Research Assistant `.env`.

In Robotics AI Operations `.env`, add:

```dotenv
ROBOTOPS_LLM_MODEL=qwen3:4b-instruct
ROBOTOPS_AGENT_BRIDGE_URL=http://host.docker.internal:8766
ROBOTOPS_AGENT_BRIDGE_KEY=PASTE_THE_SAME_PRIVATE_SECRET_HERE
```

The model name is an example, not a verified installation. The existing direct Ollama investigator remains available as a fallback only if `ROBOTOPS_AGENT_BRIDGE_URL` is unset. If the bridge URL is configured but unreachable, the request fails rather than silently falling back to another agent.

The API uses `env_file: .env` in `compose.integration.yaml`. Rebuild then recreate only the API to load this code and configuration, taking care not to remove your SQLite volume:

```powershell
$compose = @('-f','compose.integration.yaml','-f','compose.gpu.yaml','-f','compose.ops.yaml')
if (Test-Path .\compose.shmtest.yaml) { $compose += @('-f','compose.shmtest.yaml') }
docker compose @compose build api
docker compose @compose up -d --no-deps --force-recreate api
```

Check connectivity **from inside** the running container:

```powershell
docker compose @compose exec -T api python -c "import urllib.request; print(urllib.request.urlopen('http://host.docker.internal:8766/healthz',timeout=5).read().decode())"
```

Use the existing API key and a recorded incident ID, not an imaginary one:

```powershell
$env:ROBOTOPS_API_KEY = ((Get-Content .env | Where-Object { $_ -like 'ROBOTOPS_API_KEY=*' }) -split '=', 2)[1]
$headers = @{'X-API-Key'=$env:ROBOTOPS_API_KEY}
$incidentId = '2d1887a4297618d4db9e7ae3'
$investigation = Invoke-RestMethod -Method Post -Headers $headers -Uri "http://127.0.0.1:8000/v1/incidents/$incidentId/investigate"
$investigation | Select-Object id,recommendation,disposition,plan_id,rationale | Format-List
```

The example incident was previously verified; if the same state is still present, a valid `workers_zero` recommendation reports `EXISTING_PLAN_VERIFIED` and **does not** create a duplicate recovery. New eligible failed jobs can yield `PROPOSED_AWAITING_OPERATOR`, but the existing distinct operator key and approval endpoint are still necessary before execution. Verification remains a separate explicit operation.

**Security:** A bridge token is different from the API and operator keys. Keep tokens out of Git and logs. Neither the bridge nor the model receives the operator key. No shell, Docker configuration, arbitrary job arguments, or code execution is exposed by this integration. The host bridge is intentionally limited to a trusted local network.

**Resource note:** Running Qwen3 on the same 6 GiB GPU while a YOLO workload is active may cause contention. Schedule incident analysis after a failure or use a separate compute device. Live Ollama response, Docker networking, GPU telemetry, and approved recovery require workstation acceptance testing.

