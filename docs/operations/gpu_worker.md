> **Historical implementation note:** This document records an incremental development stage. Instructions to extract patch archives and statements about earlier untested features may be outdated. For the integrated repository, use [README.md](README.md) and [the current deployment runbook](docs/INTEGRATION.md).

# Containerized GPU worker, first acceptance test

This update is additive to the already-running `robotics_ai_ops_v1` Docker/MLflow integration. It replaces the existing **worker service image** with one containing CUDA PyTorch and YOLO; it does not start a second worker, change the API/MLflow images, or remove Docker volumes. It assumes `datasets/coco128/data.yaml`, the COCO128 images, and `yolo11n.pt` already exist on the Windows host, as in the earlier successful Windows evaluation.

The sample dataset is an **integration test only**. COCO128 is a subset of COCO training images and its accuracy metrics are not a benchmark on an independent test set.

## Setup

1. Save `robotops_gpu_worker_v1.zip` inside `C:\home\robotics_ai_ops_v1`; extract it there. Run the tests.

   ```powershell
   cd C:\home\robotics_ai_ops_v1
   Expand-Archive .\robotops_gpu_worker_v1.zip -DestinationPath . -Force
   python -m pytest -q
   ```

2. Confirm there are no running jobs, then stop the existing CPU worker before the swap:

   ```powershell
   $env:ROBOTOPS_API_KEY = ((Get-Content .env | Where-Object { $_ -like 'ROBOTOPS_API_KEY=*' }) -split '=', 2)[1]
   python -m robotics_ai_ops.client list
   docker compose -f compose.integration.yaml stop worker
   ```

3. Prepare the registered assets. This preserves the Windows YAML and model weights, adds `data.container.yaml` without a Windows `path`, and adds entries to `config/catalog.compose.json`. It does not download assets.

   ```powershell
   python .\scripts\prepare_gpu_assets.py
   docker compose -f compose.integration.yaml -f compose.gpu.yaml config --quiet
   ```

   The assets are mounted **read only** at `/workspace/datasets/coco128` and `/workspace/models/yolo11n.pt`. The API reads the updated catalog at startup. Your existing Docker volumes hold the job database, results, and MLflow data.

4. Build the GPU worker (the PyTorch image is several GB), then check CUDA and run an actual GPU operation *inside the container*:

   ```powershell
   docker compose -f compose.integration.yaml -f compose.gpu.yaml build worker
   docker compose -f compose.integration.yaml -f compose.gpu.yaml run --rm --no-deps worker python -c "import torch; print('torch', torch.__version__, 'CUDA build', torch.version.cuda); assert torch.cuda.is_available(), 'CUDA not visible'; x=torch.ones((64,64), device='cuda'); print('GPU computation OK:', x.device, torch.cuda.get_device_name(0))"
   ```

   Expected: `GPU computation OK: cuda:0 NVIDIA GeForce RTX 4050 Laptop GPU`. If CUDA is unavailable, do not submit GPU jobs; inspect the worker image and Compose GPU reservation.

5. Restart the API to load the updated catalog, then recreate the worker using the overlay:

   ```powershell
   docker compose -f compose.integration.yaml restart api
   docker compose -f compose.integration.yaml -f compose.gpu.yaml up -d --no-deps --force-recreate worker
   docker compose -f compose.integration.yaml -f compose.gpu.yaml ps
   python -m robotics_ai_ops.client submit --dataset coco128 --kind yolo_val --model yolo11n --device 0
   ```

   Copy the returned job `id`, then check it, and inspect the worker and tracker logs:

   ```powershell
   python -m robotics_ai_ops.client status THE_REAL_JOB_ID
   docker compose -f compose.integration.yaml -f compose.gpu.yaml logs --tail 80 worker
   docker compose -f compose.integration.yaml -f compose.gpu.yaml logs --tail 50 tracker
   ```

6. In MLflow (`http://127.0.0.1:5000`) find the completed run and inspect accuracy metrics and telemetry. A `succeeded` job and MLflow entry are required for acceptance. Model placement is supported by the successful CUDA operation in the worker and the `device: 0` evaluation request; the existing result records the *requested* device, not a separately measured kernel trace.

## Recovery

If the image build or CUDA check fails, restore the original working CPU worker without deleting any data:

```powershell
docker compose -f compose.integration.yaml up -d --no-deps --force-recreate worker
```

This returns the original CPU worker image. Do not submit `yolo_val` to it; it has no CUDA PyTorch. The new catalog entries remain registered until removed, so a client can submit a CUDA job that the CPU worker cannot execute. Keep GPU job submissions paused during rollback.

## Scope and next work

* This is one GPU worker sharing an SQLite queue and MLflow exporter on the same host, not a multi-node distributed scheduler.
* The PyTorch image and Ultralytics version are pinned, but truly immutable builds also need container digests and complete dependency lockfiles.
* Do not load arbitrary `.pt` files from untrusted submitters. Catalog entries are operator controlled. API and MLflow remain bound to localhost and lack production user authorization or TLS.
* We have not tested this Docker image on your Windows computer; the GPU and MLflow acceptance steps must be verified there.
* After successful GPU worker execution, test restart recovery and job artifact reproducibility, then move to COCO 2017 validation or actual robot data for a meaningful evaluation.

