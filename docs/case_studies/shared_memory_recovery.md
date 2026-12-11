# Case study: YOLO DataLoader bus error and verified controlled recovery

**Observed:** December 8, 2026

**System:** Windows 11, Docker Desktop and WSL 2, NVIDIA RTX 4050 Laptop GPU

**Workload:** Ultralytics YOLO11 Nano validation using COCO128, `imgsz=960`, `batch=32`, CUDA device 0

This is an incident reconstruction from the local development deployment, not a published performance benchmark or a complete root cause analysis. The COCO128 sample is not a held out evaluation set.

## Timeline and evidence

1. An initial GPU evaluation completed with the specified resolution and batch settings. This established that the workload could succeed without the later externally reserved GPU memory.
2. A separate, cancellable PyTorch process held approximately 1 GiB of GPU device memory. During the concurrent YOLO evaluation, the job `43bb7735ed6448b784a3733ff0b4fa88` failed. The worker reported:

   ```text
   RuntimeError: DataLoader worker (pid 223) is killed by signal: Bus error.
   It is possible that dataloader's workers are out of shared memory.
   Please try to raise your shared memory limit.
   ```

3. The running Docker worker reported a `/dev/shm` capacity of 1 GiB **after** the failure. No shared memory peak measurement was collected at the moment of failure. The Operations Supervisor initially recorded `UNCLASSIFIED_FAILURE`, then the updated classifier identified `DATALOADER_SHARED_MEMORY_PRESSURE`. This code explicitly describes a suspected cause.
4. A subsequent run with a 2 GiB `/dev/shm` configuration succeeded using the same model, image size, and batch size. That run reported an evaluation duration of 14.897 seconds and a peak sampled whole device GPU memory of 5,636 MiB. Conditions were not independently controlled well enough to attribute the success or runtime change solely to shared memory capacity.
5. The remediation controller proposed a separate job that preserved `batch=32`, `imgsz=960`, and `device=0` but set `workers=0` to remove multiprocess DataLoader workers. The operator explicitly approved the plan using a distinct credential.
6. The replacement job `dd131865943840c6bb7f76e6acc093d1` completed. Plan `9011d733729fc9d221d8b810` reached `VERIFIED`. Verification checked finite precision, recall and mAP metrics; the committed attempt pointer; and a matching `result.json` artifact.

## Why the incident matters

The platform did not silently reinterpret the failure as CUDA VRAM exhaustion. It used the real runtime error to classify a different possible resource bottleneck, proposed a bounded alternative, kept the original failure record, required operator review, and verified the replacement's provenance. This exercises the complete operational workflow with a genuine initial failure.

## What was and was not proven

| Observed | Not established |
| --- | --- |
| A PyTorch DataLoader worker failed with a bus error | That a measured `/dev/shm` peak exceeded 1 GiB |
| The classifier recognized the recorded signature | That the classifier has a general causal diagnosis capability |
| An operator approved a `workers=0` candidate | That this change alone caused recovery in unchanged conditions |
| The candidate succeeded and artifact verification passed | That model accuracy is equivalent or throughput improved |
| Shared memory was increased before a separate successful run | That changing Docker shared memory was the only relevant factor |

## Reproduction and follow up

For an isolated development test, first verify container resources using `docker compose exec worker df -h /dev/shm` and inspect the submitted batch and DataLoader parameters. Use the provided `compose.shmtest.yaml` only when the host can safely accommodate the larger allocation. Avoid deliberately destabilizing a shared GPU. Record `/dev/shm` occupancy **during** the run, per attempt timestamps, host RAM pressure, GPU memory pressure, and Docker worker logs. Repeat comparisons with all conditions except one controlled variable held fixed.

A stronger follow up experiment would compare a small factorial set of shared memory sizes and DataLoader worker counts at identical model weights, dataset split, batch size, image resolution, and external GPU load. Report failure rates with repetitions rather than drawing conclusions from one success or failure.

## Privacy and reproducibility

This repository contains source code and tests, not the live SQLite databases, API or operator secrets, model weights, data archives, or internal worker logs. The recorded job and remediation IDs are identifiers, not downloadable incident artifacts. The reproducible automated tests inject representative error strings into isolated fixtures, which must not be confused with recreating the original physical resource failure.

