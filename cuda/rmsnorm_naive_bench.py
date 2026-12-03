"""
Correctness + timing check for the deliberately unfused 3-kernel CUDA
RMSNorm baseline, before we profile it against the fused version with
Nsight Compute.
"""
import os

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load

EPS = 1e-6

print("Compiling naive CUDA extension...")
ext = load(
    name="rmsnorm_cuda_naive_ext",
    sources=[os.path.join(os.path.dirname(__file__), "rmsnorm_naive.cu")],
    extra_cuda_cflags=["-O3", "-Xcompiler", "/Zc:preprocessor"],
    verbose=False,
)


def rmsnorm_cuda_naive(x, w, eps=EPS):
    return ext.rmsnorm_naive(x, w, eps)


def rmsnorm_native(x, w, eps=EPS):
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
        got = rmsnorm_cuda_naive(x, w)
        ok = torch.allclose(got, ref, atol=1e-2, rtol=1e-2)
        max_err = (got - ref).abs().max().item()
        print(f"  shape {str((rows, cols)):>12}: {'PASS' if ok else 'FAIL'}  (max err {max_err:.2e})")
        assert ok, f"naive CUDA RMSNorm wrong at shape {(rows, cols)}"

    print("\nTiming at (2048, 4096):")
    x = torch.randn(2048, 4096, device="cuda", dtype=torch.float32)
    w = torch.randn(4096, device="cuda", dtype=torch.float32)
    t_naive_cuda = bench_us(rmsnorm_cuda_naive, x, w)
    print(f"  unfused 3-kernel CUDA: {t_naive_cuda:.1f} us")
