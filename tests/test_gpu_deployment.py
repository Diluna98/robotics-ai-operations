from pathlib import Path
import importlib.util
import json
import yaml
import pytest

SPEC = importlib.util.spec_from_file_location('prepare_gpu_assets', Path(__file__).resolve().parents[1] / 'scripts' / 'prepare_gpu_assets.py')
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def fake_project(tmp_path):
    root = tmp_path / 'datasets/coco128'
    (root / 'images/train2017').mkdir(parents=True)
    (root / 'images/train2017/a.jpg').write_bytes(b'fake image for path validation')
    (root / 'data.yaml').write_text('path: "C:/old/windows/path"\nval: images/train2017\nnames: [person]\n', encoding='utf-8')
    (tmp_path / 'yolo11n.pt').write_bytes(b'trusted weights fixture')
    (tmp_path / 'config').mkdir()
    (tmp_path / 'config/catalog.compose.json').write_text(json.dumps({
        'datasets': {'demo_cones': {'root': '/workspace/fixtures/demo_cones', 'yaml': 'data.yaml'}},
        'models': {'preexisting': {'path': '/workspace/models/existing.pt'}},
    }), encoding='utf-8')
    return root


def test_preparation_preserves_other_entries_and_windows_yaml(tmp_path):
    dataset = fake_project(tmp_path)
    original = (dataset / 'data.yaml').read_text(encoding='utf-8')
    original_weights = (tmp_path / 'yolo11n.pt').read_bytes()
    catalog = module.prepare(tmp_path)
    assert (dataset / 'data.yaml').read_text(encoding='utf-8') == original
    assert (tmp_path / 'yolo11n.pt').read_bytes() == original_weights
    assert yaml.safe_load((dataset / 'data.container.yaml').read_text())['val'] == 'images/train2017'
    assert 'path' not in yaml.safe_load((dataset / 'data.container.yaml').read_text())
    assert 'download' not in yaml.safe_load((dataset / 'data.container.yaml').read_text())
    assert 'demo_cones' in catalog['datasets']
    assert 'preexisting' in catalog['models']
    assert catalog['datasets']['coco128']['root'] == '/workspace/datasets/coco128'
    assert catalog['models']['yolo11n']['path'] == '/workspace/models/yolo11n.pt'
    assert module.prepare(tmp_path) == catalog  # idempotent


def test_missing_weights_does_not_change_catalog(tmp_path):
    fake_project(tmp_path)
    path = tmp_path / 'config/catalog.compose.json'
    previous = path.read_bytes()
    (tmp_path / 'yolo11n.pt').unlink()
    with pytest.raises(FileNotFoundError):
        module.prepare(tmp_path)
    assert path.read_bytes() == previous


def test_rejects_malicious_validation_path(tmp_path):
    dataset = fake_project(tmp_path)
    (dataset / 'data.yaml').write_text('val: ../../outside\nnames: [person]\n')
    with pytest.raises(ValueError):
        module.prepare(tmp_path)


def test_gpu_compose_overrides_existing_worker_only():
    overlay = yaml.safe_load((Path(__file__).resolve().parents[1] / 'compose.gpu.yaml').read_text())
    assert list(overlay['services']) == ['worker']
    worker = overlay['services']['worker']
    assert worker['build']['dockerfile'] == 'Dockerfile.gpu'
    mounts = {m['target']:m for m in worker['volumes']}
    assert mounts['/workspace/datasets/coco128']['read_only']
    assert mounts['/workspace/models/yolo11n.pt']['read_only']
    devices = worker['deploy']['resources']['reservations']['devices']
    assert devices[0]['capabilities'] == ['gpu']
