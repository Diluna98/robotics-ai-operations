"""Process settings and trusted local dataset/model registry."""
from dataclasses import dataclass
import json
import os
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    db_path: Path
    catalog_path: Path
    artifact_root: Path
    api_key: str
    lease_s: float = 120.0
    poll_s: float = 1.0
    telemetry_interval_s: float = 1.0

    @classmethod
    def from_env(cls):
        return cls(
            db_path=Path(os.environ.get("ROBOTOPS_DB", "state/jobs.sqlite3")).resolve(),
            catalog_path=Path(os.environ.get("ROBOTOPS_CATALOG", "config/catalog.json")).resolve(),
            artifact_root=Path(os.environ.get("ROBOTOPS_ARTIFACTS", "artifacts")).resolve(),
            api_key=os.environ.get("ROBOTOPS_API_KEY", ""),
            lease_s=float(os.environ.get("ROBOTOPS_LEASE_SECONDS", "120")),
            poll_s=float(os.environ.get("ROBOTOPS_POLL_SECONDS", "1")),
            telemetry_interval_s=float(os.environ.get("ROBOTOPS_TELEMETRY_SECONDS", "1")),
        )


def load_catalog(path: Path) -> dict:
    """Catalog owner selects trusted paths. API callers can select IDs only."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Catalog must be an object")
    datasets = data.get("datasets", {})
    models = data.get("models", {})
    if not isinstance(datasets, dict) or not isinstance(models, dict):
        raise ValueError("Catalog datasets and models must be objects")
    # Paths in the catalog resolve relative to the project working directory.
    return {"datasets": datasets, "models": models}


def dataset_entry(catalog: dict, dataset_id: str) -> tuple[Path, Path]:
    record = catalog["datasets"][dataset_id]
    if not isinstance(record, dict) or "root" not in record:
        raise ValueError("Dataset catalog entry requires root")
    root = Path(record["root"]).expanduser().resolve()
    yaml_rel = Path(record.get("yaml", "data.yaml"))
    yaml_file = (root / yaml_rel).resolve()
    if not yaml_file.is_relative_to(root) or yaml_file.suffix.lower() not in {".yaml", ".yml"}:
        raise ValueError("Dataset YAML must be inside dataset root")
    return root, yaml_file


def model_entry(catalog: dict, model_id: str) -> Path:
    record = catalog["models"][model_id]
    if not isinstance(record, dict) or "path" not in record:
        raise ValueError("Model catalog entry requires path")
    return Path(record["path"]).expanduser().resolve()
