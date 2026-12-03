"""
RMSNorm as a hand-written CUDA kernel, loaded as a PyTorch C++/CUDA extension
(rmsnorm_fused.cu), checked for correctness, and benchmarked against
naive PyTorch, PyTorch's native F.rms_norm, and the from-scratch Triton
version (../triton/rmsnorm.py).
"""

import os
import sys

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "triton"))
from rmsnorm import rmsnorm_triton

EPS = 1e-6

print("Compiling CUDA extension (first run only -- this can take a minute)...")
rmsnorm_ext = load(
    name="rmsnorm_cuda_ext",
    sources=[os.path.join(os.path.dirname(__file__), "rmsnorm_fused.cu")],
    extra_cuda_cflags=["-O3", "-Xcompiler", "/Zc:preprocessor"],
    verbose=True,
)


def rmsnorm_cuda(x: torch.Tensor, w: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    return rmsnorm_ext.rmsnorm(x, w, eps)


def rmsnorm_naive(x: torch.Tensor, w: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    x32 = x.float()
    rms = torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x32 * rms).to(x.dtype) * w


def rmsnorm_native(x: torch.Tensor, w: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    return F.rms_norm(x, (x.shape[-1],), w, eps)


def bench_us(fn, x, w, warmup=25, iters=100) -> float:
    for _ in range(warmup):
        fn(x, w)
    torch.cuda.synchronize()
    samples = []
    for _ in range(5):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            fn(x, w)
        end.record()
        torch.cuda.synchronize()
        samples.append(start.elapsed_time(end) / iters * 1000)
    samples.sort()
    return samples[len(samples) // 2]


if __name__ == "__main__":
    print(f"\nGPU: {torch.cuda.get_device_name(0)}\n")

    print("Correctness checks:")
    for rows, cols in [(256, 1024), (2048, 4096), (37, 3000)]:
        x = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        w = torch.randn(cols, device="cuda", dtype=torch.float32)
        ref = rmsnorm_native(x, w)
        got = rmsnorm_cuda(x, w)
        ok = torch.allclose(got, ref, atol=1e-2, rtol=1e-2)
        max_err = (got - ref).abs().max().item()
        print(f"  shape {str((rows, cols)):>12}: {'PASS' if ok else 'FAIL'}  (max err {max_err:.2e})")
        assert ok, f"CUDA RMSNorm wrong at shape {(rows, cols)}"

    print("\nBenchmark (dtype=float32):")
    print(f"{'shape':>14} {'naive_us':>10} {'native_us':>10} {'triton_us':>10} {'cuda_us':>10} {'cuda_GB/s':>10}")
    print("-" * 72)
    for rows, cols in [(256, 1024), (2048, 4096), (4096, 8192), (1024, 16384)]:
        x = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        w = torch.randn(cols, device="cuda", dtype=torch.float32)

        t_naive = bench_us(rmsnorm_naive, x, w)
        t_native = bench_us(rmsnorm_native, x, w)
        t_triton = bench_us(rmsnorm_triton, x, w)
        t_cuda = bench_us(rmsnorm_cuda, x, w)

        nbytes = (rows * cols + cols + rows * cols) * x.element_size()
        gbs = nbytes / (t_cuda * 1e-6) / 1e9

        print(f"{str((rows, cols)):>14} {t_naive:>10.1f} {t_native:>10.1f} {t_triton:>10.1f} {t_cuda:>10.1f} {gbs:>10.0f}")
