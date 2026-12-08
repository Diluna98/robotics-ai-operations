from robotics_ai_ops.evaluation import audit_dataset, EvaluationError
import pytest


def test_audit_valid_labels_and_background(sandbox):
    settings, catalog, root = sandbox
    (root / "images" / "val" / "background.png").write_bytes(b"fake")
    report=audit_dataset(catalog,"lab")
    assert report["validation_images"]==2
    assert report["annotated_images"]==1
    assert report["background_images"]==1
    assert report["class_distribution"]=={"cone":1}
    assert report["passed"]


def test_audit_detects_invalid_bounds_and_orphans(sandbox):
    _, catalog, root = sandbox
    (root / "labels" / "val" / "one.txt").write_text("1 0.99 0.5 0.4 0.1\n2 0.4 0.4 0.2 0.2\n")
    (root / "labels" / "val" / "ghost.txt").write_text("0 0.5 0.5 0.1 0.1\n")
    report=audit_dataset(catalog,"lab")
    assert report["invalid_label_lines"]==2
    assert report["orphan_labels"]==["labels/val/ghost.txt"]
    assert not report["passed"]


def test_rejects_escape_yaml(sandbox):
    _, catalog, root = sandbox
    (root / "data.yaml").write_text("val: ../../outside\nnames: [cone]\n")
    with pytest.raises(EvaluationError):
        audit_dataset(catalog,"lab")


def test_rejects_empty_dataset(sandbox):
    _, catalog, root = sandbox
    (root / "images" / "val" / "one.jpg").unlink()
    with pytest.raises(EvaluationError):
        audit_dataset(catalog,"lab")


def test_yolo_validation_uses_registered_model_and_metrics(sandbox, tmp_path, monkeypatch):
    from robotics_ai_ops.evaluation import yolo_validate
    import types
    import sys
    _,catalog,root=sandbox
    weights=tmp_path/"cone.pt"
    weights.write_bytes(b"mock weights only")
    catalog["models"]["detector"]={"path":str(weights)}
    seen={}
    class MockYOLO:
        task="detect"
        def __init__(self,path):
            seen["weights"]=path
        def val(self,**kwargs):
            seen["kwargs"]=kwargs
            return types.SimpleNamespace(box=types.SimpleNamespace(mp=0.75,mr=0.6,map50=0.8,map=0.55))
    monkeypatch.setitem(sys.modules,"ultralytics",types.SimpleNamespace(YOLO=MockYOLO))
    result=yolo_validate(catalog,"lab","detector",tmp_path/"out",{"device":"cpu","batch":2})
    assert result["map50_95"]==.55
    assert seen["weights"]==str(weights)
    assert seen["kwargs"]["data"]==str(root/"data.yaml")
    assert seen["kwargs"]["device"]=="cpu"
