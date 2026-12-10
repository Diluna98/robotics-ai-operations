import os
import pytest

@pytest.mark.skipif(os.environ.get("ROBOTOPS_TEST_GPU")!="1",reason="Opt-in CUDA worker acceptance test")
def test_fused_kernel_correctness_on_cuda():
    from robotics_ai_ops.kernel_demo import run_gpu_demo
    report=run_gpu_demo(size=1003,repeats=3)
    assert report["correctness_passed"] is True
    assert report["max_abs_error"] <= 0.0001
    assert report["triton_ms"] > 0
