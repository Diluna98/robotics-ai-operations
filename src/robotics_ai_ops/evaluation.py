"""Real YOLO dataset quality audit and optional Ultralytics detection validation."""
from collections import Counter
from pathlib import Path
import math
import time
import yaml
from .settings import dataset_entry, model_entry

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class EvaluationError(Exception):
    """A deterministic invalid dataset/model input, do not retry automatically."""


def _dataset_info(catalog, dataset_id):
    root, yaml_file = dataset_entry(catalog, dataset_id)
    if not root.is_dir() or not yaml_file.is_file():
        raise EvaluationError("Registered dataset root or data YAML is missing")
    doc = yaml.safe_load(yaml_file.read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise EvaluationError("Dataset YAML must contain a mapping")
    names = doc.get("names")
    if isinstance(names, dict):
        labels = [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
    elif isinstance(names, list):
        labels = [str(x) for x in names]
    else:
        raise EvaluationError("Dataset YAML must define class names")
    if not labels:
        raise EvaluationError("At least one class is required")
    nc = doc.get("nc", len(labels))
    if nc != len(labels):
        raise EvaluationError("Class count does not match class names")
    base = root
    if "path" in doc:
        base = (root / str(doc["path"])).resolve()
    if not base.is_relative_to(root):
        raise EvaluationError("Dataset YAML path must be inside registered root")
    if "val" not in doc or not isinstance(doc["val"], str):
        raise EvaluationError("Dataset YAML requires a validation image directory")
    images = (base / doc["val"]).resolve()
    if not images.is_relative_to(root) or not images.is_dir():
        raise EvaluationError("Validation image directory missing or outside registered root")
    return root, yaml_file, labels, images


def _label_for(image: Path, root: Path):
    relative = image.relative_to(root)
    bits = list(relative.parts)
    if "images" not in bits:
        raise EvaluationError("Expected images directory in validation image path")
    # Standard Ultralytics layout replaces the images directory with labels.
    bits[bits.index("images")] = "labels"
    return root.joinpath(*bits).with_suffix(".txt")


def audit_dataset(catalog, dataset_id, max_issues=30):
    start = time.monotonic()
    root, _, names, image_dir = _dataset_info(catalog, dataset_id)
    images = sorted(p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        raise EvaluationError("No validation images found")
    counts = Counter()
    issues = []
    all_labels = set()
    bad_lines = 0
    annotated = 0
    backgrounds = 0
    boxes = 0
    for image in images:
        if not image.resolve().is_relative_to(root):
            raise EvaluationError("Image symlink escapes registered dataset root")
        label = _label_for(image, root)
        all_labels.add(label)
        if not label.is_file():
            backgrounds += 1
            continue  # Unlabeled images are legal negative examples in YOLO.
        if not label.resolve().is_relative_to(root):
            raise EvaluationError("Label symlink escapes registered dataset root")
        annotated += 1
        for number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), start=1):
            values = line.split()
            if not values:
                continue
            valid = True
            try:
                if len(values) != 5:
                    raise ValueError("expected 5 values")
                category = int(values[0])
                if values[0] != str(category) or not 0 <= category < len(names):
                    raise ValueError("invalid category")
                x, y, w, h = map(float, values[1:])
                if (not all(map(math.isfinite, (x, y, w, h))) or
                    not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1) or
                    not (0 <= x - w/2 and x + w/2 <= 1 and
                         0 <= y - h/2 and y + h/2 <= 1)):
                    raise ValueError("invalid normalized box")
            except (TypeError, ValueError):
                valid = False
            if not valid:
                bad_lines += 1
                if len(issues) < max_issues:
                    issues.append({"image": str(image.relative_to(root)), "line": number,
                                   "issue": "invalid class or normalized bounding box"})
            else:
                boxes += 1
                counts[names[category]] += 1
    # Orphan labels in the matching labels/val subtree are suspicious.
    orphan_labels = []
    label_dir = _label_for(image_dir / "__label_root_probe.jpg", root).parent
    if label_dir.is_dir():
        for p in label_dir.rglob("*.txt"):
            if p not in all_labels:
                orphan_labels.append(p.relative_to(root).as_posix())
    return {
        "kind": "dataset_audit", "dataset_id": dataset_id,
        "validation_images": len(images), "annotated_images": annotated,
        "background_images": backgrounds, "valid_boxes": boxes,
        "invalid_label_lines": bad_lines, "orphan_labels": orphan_labels[:max_issues],
        "class_distribution": dict(counts), "classes": names,
        "issues": issues, "passed": bad_lines == 0 and not orphan_labels,
        "duration_s": round(time.monotonic()-start, 4),
        "note": "An annotation audit is not model accuracy evaluation. Background images may have no label file.",
    }


def yolo_validate(catalog, dataset_id, model_id, artifact_dir: Path, params: dict):
    """Runs Ultralytics detection validation on a registered local model and dataset."""
    _, dataset_yaml, _, _ = _dataset_info(catalog, dataset_id)
    model_file = model_entry(catalog, model_id)
    if not model_file.is_file():
        raise EvaluationError("Registered model weights file is missing")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise EvaluationError("Install vision extra: pip install -e '.[vision]'") from exc
    start = time.monotonic()
    model = YOLO(str(model_file))
    if model.task != "detect":
        raise EvaluationError("This version supports object detection models only")
    # Val runs only on registered local assets, never a URL supplied through the API.
    # Explicit workers=0 disables multiprocessing DataLoader workers and is a
    # controlled mitigation for suspected /dev/shm pressure. Legacy jobs keep
    # their original Ultralytics default by omitting the argument entirely.
    loader_kwargs = {"workers": params["workers"]} if "workers" in params else {}
    metrics = model.val(
        data=str(dataset_yaml), imgsz=params.get("imgsz", 640),
        batch=params.get("batch", 4), device=params.get("device", "cpu"),
        split="val", plots=False, verbose=False,
        project=str(artifact_dir), name="yolo_val", exist_ok=True,
        **loader_kwargs,
    )
    return {
        "kind": "yolo_val", "model_id": model_id, "dataset_id": dataset_id,
        "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50), "map50_95": float(metrics.box.map),
        "duration_s": round(time.monotonic()-start, 4),
        "device_requested": params.get("device", "cpu"),
        **({"workers_requested": params["workers"]} if "workers" in params else {}),
        "outputs": "yolo_val", "note": "Detection accuracy computed by Ultralytics validation; use a fixed dataset split for comparisons.",
    }


def evaluate(job: dict, catalog: dict, artifact_dir: Path) -> dict:
    if job["kind"] == "dataset_audit":
        return audit_dataset(catalog, job["dataset_id"])
    if job["kind"] == "yolo_val":
        return yolo_validate(catalog, job["dataset_id"], job["model_id"],
                             artifact_dir, job["parameters"])
    raise EvaluationError("Unsupported job type")
