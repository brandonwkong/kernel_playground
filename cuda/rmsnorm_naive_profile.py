"""
Single-shot call to the naive 3-kernel CUDA RMSNorm baseline, meant to be
run under Nsight Compute (ncu) for a direct before/after comparison
against the fused kernel's profile.
"""
import os

import torch
from torch.utils.cpp_extension import load

ext = load(
    name="rmsnorm_cuda_naive_ext",
    sources=[os.path.join(os.path.dirname(__file__), "rmsnorm_naive.cu")],
    extra_cuda_cflags=["-O3", "-Xcompiler", "/Zc:preprocessor"],
    verbose=False,
)

rows, cols = 2048, 4096
x = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
w = torch.randn(cols, device="cuda", dtype=torch.float32)

for _ in range(3):
    ext.rmsnorm_naive(x, w, 1e-6)
torch.cuda.synchronize()

out = ext.rmsnorm_naive(x, w, 1e-6)
torch.cuda.synchronize()
