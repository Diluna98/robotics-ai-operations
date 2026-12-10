import pytest
from robotics_ai_ops.kernel_demo import compare_reports

BASE={"schema":1,"operation":"fused_relu_axpy","gpu":"NVIDIA Test GPU","dtype":"float32","size":1000,"triton_ms":1.0}

def test_kernel_regression_passes_within_tolerance():
    assert compare_reports(BASE,{**BASE,"triton_ms":1.2},max_regression=.25)["passed"]

def test_kernel_regression_fails_on_slowdown():
    result=compare_reports(BASE,{**BASE,"triton_ms":1.35},max_regression=.25)
    assert not result["passed"]
    assert result["regression_percent"]==pytest.approx(35)

def test_kernel_baseline_rejects_mismatched_environment():
    with pytest.raises(ValueError,match="environment"):
        compare_reports(BASE,{**BASE,"gpu":"Different GPU"})

def test_kernel_baseline_rejects_missing_or_zero_measurement():
    with pytest.raises(ValueError):
        compare_reports(BASE,{**BASE,"triton_ms":0})
