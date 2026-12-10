"""One fused Triton GPU kernel, numerical checks, and benchmark regression gating.

The compute demo is intentionally isolated from production job scheduling.
GPU imports are lazy so baseline comparison works on CPU-only CI runners.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def compare_reports(baseline: dict, current: dict, *, max_regression=0.25) -> dict:
    if not 0 <= max_regression <= 5:
        raise ValueError("Invalid regression tolerance")
    if baseline.get("schema") != 1 or current.get("schema") != 1:
        raise ValueError("Incompatible benchmark schemas")
    for key in ("gpu", "dtype", "size", "operation"):
        if baseline.get(key) != current.get(key):
            raise ValueError(f"Different benchmark environment: {key}")
    b = baseline.get("triton_ms")
    c = current.get("triton_ms")
    if not isinstance(b,(float,int)) or not isinstance(c,(float,int)) or b <= 0 or c <= 0:
        raise ValueError("Missing or invalid latency measurements")
    ratio=float(c)/float(b)
    return {"ratio":ratio,"regression_percent":(ratio-1)*100,
            "max_regression_percent":max_regression*100,"passed":ratio<=1+max_regression}


def run_gpu_demo(size: int, repeats: int = 5) -> dict:
    if size < 1 or size > 4_194_304 or repeats < 3 or repeats > 25:
        raise ValueError("Unsafe or invalid benchmark size/repetition count")
    try:
        import torch
        import triton
        import triton.testing
        from .kernel_triton import fused_relu_axpy
    except ImportError as exc:
        raise RuntimeError("Run in the Linux CUDA worker image with torch and Triton") from exc
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device unavailable")

    def reference(a,b,c):
        return torch.relu(a*b+c)

    torch.manual_seed(47)
    # Check irregular tails, tiny sizes and the benchmark shape.
    max_error=0.0
    for n in (1,17,257,1003,size):
        a=torch.randn(n,device="cuda",dtype=torch.float32)
        b=torch.randn(n,device="cuda",dtype=torch.float32)
        c=torch.randn(n,device="cuda",dtype=torch.float32)
        expected=reference(a,b,c)
        observed=fused_relu_axpy(a,b,c)
        try:
            torch.testing.assert_close(observed,expected,rtol=2e-5,atol=2e-6)
        except AssertionError as exc:
            raise RuntimeError(f"Kernel correctness failed for n={n}") from exc
        max_error=max(max_error,(expected-observed).abs().max().item())
    a=torch.randn(size,device="cuda",dtype=torch.float32)
    b=torch.randn(size,device="cuda",dtype=torch.float32)
    c=torch.randn(size,device="cuda",dtype=torch.float32)
    # First compilation and CUDA initialization are excluded from timing.
    fused_relu_axpy(a,b,c);reference(a,b,c);torch.cuda.synchronize()
    torch_ms=sorted(triton.testing.do_bench(lambda:reference(a,b,c)) for _ in range(repeats))[repeats//2]
    triton_ms=sorted(triton.testing.do_bench(lambda:fused_relu_axpy(a,b,c)) for _ in range(repeats))[repeats//2]
    return {"schema":1,"operation":"fused_relu_axpy","gpu":torch.cuda.get_device_name(0),
            "torch":torch.__version__,"triton":triton.__version__,"dtype":"float32","size":size,
            "torch_ms":round(float(torch_ms),6),"triton_ms":round(float(triton_ms),6),
            "speedup":round(float(torch_ms)/float(triton_ms),4),"max_abs_error":max_error,
            "correctness_passed":True,"repeats":repeats,
            "note":"One GPU; warmed median benchmark; no universal speedup claim"}


def main(argv=None):
    p=argparse.ArgumentParser(description="Triton fused operator correctness and regression demo")
    sub=p.add_subparsers(dest="mode",required=True)
    bench=sub.add_parser("bench")
    bench.add_argument("--size",type=int,default=1_048_576)
    bench.add_argument("--repeats",type=int,default=5)
    check=sub.add_parser("check")
    check.add_argument("--baseline",type=Path,required=True)
    check.add_argument("--current",type=Path,required=True)
    check.add_argument("--max-regression",type=float,default=0.25)
    args=p.parse_args(argv)
    if args.mode=="bench":
        print(json.dumps(run_gpu_demo(args.size,args.repeats),indent=2))
    else:
        outcome=compare_reports(json.loads(args.baseline.read_text()),json.loads(args.current.read_text()),max_regression=args.max_regression)
        print(json.dumps(outcome,indent=2))
        if not outcome["passed"]:
            raise SystemExit(1)

if __name__ == "__main__":
    main()
