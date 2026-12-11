# Continuous integration and validation boundaries

The repository has two complementary GitHub Actions workflows.

## Python tests

`.github/workflows/test.yml` installs the Python package and runs `python -m pytest -q` on Ubuntu and Windows using Python 3.11. It covers application logic, database state transitions, and regression tests without requiring external services.

## Docker CPU integration

`.github/workflows/docker-integration.yml` runs only on GitHub hosted Ubuntu runners and uses `compose.integration.yaml`. It creates unique local credentials, builds and launches the API, independent CPU worker, MLflow tracking server, and asynchronous exporter. It does not use the GPU Compose overlay.

The smoke script `scripts/ci_docker_smoke.py` checks:

1. The API reports database readiness and rejects an unauthenticated request.
2. The registered synthetic `demo_cones` fixture can be submitted as a CPU annotation audit.
3. The independent worker completes the job and stores valid audit output with a committed attempt reference.
4. The persisted job contains expected submission, claim, and completion events.
5. The MLflow exporter publishes a finished tracking run for the same job, with audit metrics.

The workflow collects Compose logs if a step fails and stops its isolated containers after execution. It does not delete persistent Docker volumes in a developer's deployment. GitHub hosted runners are ephemeral.

The workflow is an integration acceptance check, not a throughput or accuracy benchmark. It uses no private robot images, local model weights, external GPU processes, or CUDA drivers. Its credentials are generated for the workflow run and excluded from Git.

## Run the CPU integration test locally

Use a development checkout and an otherwise idle localhost. Copy `.env.example` to `.env` and replace the example credentials with separate random values. Do not use production or lab credentials. Then:

```powershell
$env:COMPOSE_PROJECT_NAME = "robotops_ci_local"
$env:COMPOSE_FILE = "compose.integration.yaml"
docker compose config --quiet
docker compose up -d --build --wait --wait-timeout 300
python scripts/ci_docker_smoke.py
docker compose down --remove-orphans
```

The local script submits a new job. Do not run it against a shared laboratory database or a public endpoint. If an earlier process is already listening on ports 8000 or 5000, stop that process before testing. The script reads only the local `.env` file and does not print credentials.

## Real NVIDIA GPU acceptance remains separate

GPU validation requires a trusted local dataset and model, a GPU equipped host, CUDA enabled PyTorch inside the worker, and the controlled `compose.gpu.yaml` overlay. Tests should verify GPU visibility, actual model execution, artifact publication, and incident behavior on a dedicated machine. Do not advertise CUDA acceptance based on the Ubuntu hosted CPU workflow.

A future dedicated runner can perform GPU acceptance with explicit safeguards for workload isolation, credentials, data licensing, disk usage, job timeouts, and hardware availability. Do not attach this workflow to a shared research GPU without an isolation plan.

