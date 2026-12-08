import json
from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from robotics_ai_ops.api import create_app
from robotics_ai_ops.settings import Settings


@pytest.fixture
def sandbox(tmp_path):
    root = tmp_path / "dataset"
    images = root / "images" / "val"
    labels = root / "labels" / "val"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    (root / "data.yaml").write_text("val: images/val\nnames: [cone, drill]\n", encoding="utf-8")
    (images / "one.jpg").write_bytes(b"not a real photo, dataset audit only validates annotations")
    (labels / "one.txt").write_text("0 0.5 0.5 0.3 0.3\n", encoding="utf-8")
    registry = tmp_path / "catalog.json"
    registry.write_text(json.dumps({"datasets":{"lab":{"root":str(root),"yaml":"data.yaml"}}, "models":{}}))
    settings = Settings(db_path=tmp_path / "db.sqlite3", catalog_path=registry,
                        artifact_root=tmp_path / "artifacts", api_key="integration_test_secure_key")
    return settings, {"datasets":{"lab":{"root":str(root),"yaml":"data.yaml"}},"models":{}}, root


@pytest.fixture
def client(sandbox):
    settings, _, _ = sandbox
    return TestClient(create_app(settings))


@pytest.fixture
def auth(sandbox):
    settings, _, _ = sandbox
    return {"X-API-Key":settings.api_key}
