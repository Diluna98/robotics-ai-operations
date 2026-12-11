# Lab pilot plan: robot perception model evaluation

## Purpose

Replace manual execution of object detection evaluation commands with a durable, accessible evaluation service. This pilot is intended for genuine lab work, not a synthetic scheduling comparison.

## Proposed real workload

Evaluate the cone or drill detector trained from TurtleBot4 camera recordings on a held out, annotated validation set. A lab researcher uses the HTTP API to submit the registered dataset and weights; the worker produces mAP metrics and an auditable job record.

## Before the pilot

1. Confirm permission to use video, images and annotations. Do not copy raw video or private data into a public repository.
2. Export a YOLO format validation dataset with images and annotation text files. Check class mappings and camera selection.
3. Train or obtain a local object detector with weights stored in an administrator approved model directory.
4. Document a fixed dataset split and model file digest. Capture GPU type, driver, CUDA and library versions.
5. Set the catalog to the actual dataset and weights. Use the `dataset_audit` task first; fix label problems before model evaluation.

## Acceptance demonstration

1. A separate researcher submits a job using the HTTP API or client command.
2. The worker starts independently of the API and completes a registered `yolo_val` job on the GPU.
3. The service persists precision, recall and both mAP metrics; results match a reference Ultralytics CLI validation on the same weights and data.
4. Restart the API and confirm the result and events remain retrievable.
5. Stop a worker during a validation run and verify eventual recovery, recording duplicate GPU execution if it occurs.
6. Record at least one actual user issue and resolution, with repository commit or pull request references.

## Documentation to produce from real pilot

* Reproducible data/model registration guide without embedding lab data in Git.
* Performance and correctness validation logs, including a failure injection report.
* Issues and changes requested by real users, resolved with tests.
* Deployment runbook and operational limitations, reviewed by a collaborator.

Do not claim production reliability, field adoption, a validated GPU performance improvement, or AMD ROCm experience until verified in the corresponding environment.

