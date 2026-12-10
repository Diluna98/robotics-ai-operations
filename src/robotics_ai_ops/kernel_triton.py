"""CUDA-only fused multiply-add and ReLU demonstration kernel.

Imported lazily by kernel_demo so CPU CI does not require Triton.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def fused_relu_axpy_kernel(X, Y, Z, OUT, N: tl.constexpr, BLOCK: tl.constexpr):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = idx < N
    a = tl.load(X + idx, mask=mask, other=0)
    b = tl.load(Y + idx, mask=mask, other=0)
    c = tl.load(Z + idx, mask=mask, other=0)
    out = tl.maximum(a * b + c, 0.0)
    tl.store(OUT + idx, out, mask=mask)


def fused_relu_axpy(a, b, c):
    if a.device.type != "cuda" or a.dtype != torch.float32 or not (a.is_contiguous() and b.is_contiguous() and c.is_contiguous()):
        raise ValueError("Kernel requires contiguous CUDA float32 tensors")
    if a.shape != b.shape or a.shape != c.shape:
        raise ValueError("Input tensor shapes must match")
    out = torch.empty_like(a)
    fused_relu_axpy_kernel[(triton.cdiv(a.numel(), 256),)](
        a, b, c, out, a.numel(), BLOCK=256)
    return out
