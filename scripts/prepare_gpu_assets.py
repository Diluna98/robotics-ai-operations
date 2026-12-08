"""Prepare registered, read-only host assets for the Linux GPU worker.

Does not download, train, or alter the original dataset YAML or model weights.
Only updates the Docker catalog and creates data.container.yaml for the existing COCO128 dataset.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PureWindowsPath
import yaml


def _relative_validation_path(root: Path, raw: str) -> Path:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Dataset YAML must have a relative val image directory")
    win = PureWindowsPath(raw)
    rel = Path(raw)
    if win.is_absolute() or win.drive or rel.is_absolute() or '..' in rel.parts:
        raise ValueError("val must be relative to dataset root and not escape it")
    destination = (root / rel).resolve()
    if not destination.is_relative_to(root.resolve()) or not destination.is_dir():
        raise ValueError("Validation directory is missing or outside dataset root: " + raw)
    if not any(p.is_file() and p.suffix.lower() in {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
               for p in destination.rglob('*')):
        raise ValueError("Validation directory contains no supported images")
    return destination


def prepare(project: Path) -> dict:
    project = project.resolve()
    dataset = project / 'datasets' / 'coco128'
    yaml_file = dataset / 'data.yaml'
    weights = project / 'yolo11n.pt'
    catalog_file = project / 'config' / 'catalog.compose.json'
    if not yaml_file.is_file():
        raise FileNotFoundError(f"Missing {yaml_file}. Prepare COCO128 first.")
    if not weights.is_file():
        raise FileNotFoundError(f"Missing {weights}. Download trusted YOLO11 Nano weights first.")
    if not catalog_file.is_file():
        raise FileNotFoundError(f"Missing {catalog_file}. Install the Docker integration first.")
    data = yaml.safe_load(yaml_file.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError("data.yaml must be a YAML mapping")
    # The previous host configuration contains an absolute Windows 'path' value.
    # Ultralytics should instead resolve val relative to this Linux-mounted YAML.
    _relative_validation_path(dataset, data.get('val'))
    container_data = dict(data)
    container_data.pop('path', None)
    container_data.pop('download', None)
    container_yaml = dataset / 'data.container.yaml'
    container_yaml.write_text(yaml.safe_dump(container_data, sort_keys=False), encoding='utf-8')
    catalog = json.loads(catalog_file.read_text(encoding='utf-8'))
    if not isinstance(catalog, dict) or not isinstance(catalog.get('datasets'), dict) or not isinstance(catalog.get('models'), dict):
        raise ValueError("Invalid compose catalog")
    catalog['datasets']['coco128'] = {
        'root': '/workspace/datasets/coco128',
        'yaml': 'data.container.yaml',
    }
    catalog['models']['yolo11n'] = {'path': '/workspace/models/yolo11n.pt'}
    # Preserve other registered datasets/models and avoid a partially written catalog.
    temp = catalog_file.with_suffix('.json.tmp')
    temp.write_text(json.dumps(catalog, indent=2) + '\n', encoding='utf-8')
    temp.replace(catalog_file)
    return catalog


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    catalog = prepare(args.project)
    print('Prepared /workspace/datasets/coco128/data.container.yaml')
    print('Registered datasets:', ', '.join(sorted(catalog['datasets'])))
    print('Registered models:', ', '.join(sorted(catalog['models'])))
    print('Original dataset YAML and model weights unchanged.')


if __name__ == '__main__':
    main()
