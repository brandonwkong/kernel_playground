"""
Single-shot call to the CUDA RMSNorm kernel, meant to be run under
Nsight Compute (ncu), not timed here -- ncu does the timing/measurement.
"""
import os

import torch
from torch.utils.cpp_extension import load

rmsnorm_ext = load(
    name="rmsnorm_cuda_ext",
    sources=[os.path.join(os.path.dirname(__file__), "rmsnorm_fused.cu")],
    extra_cuda_cflags=["-O3", "-Xcompiler", "/Zc:preprocessor"],
    verbose=False,
)

rows, cols = 2048, 4096
x = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
w = torch.randn(cols, device="cuda", dtype=torch.float32)

# a couple of warmup calls so the one ncu measures isn't paying first-touch
# allocator costs, then exactly one call for ncu to actually profile
for _ in range(3):
    rmsnorm_ext.rmsnorm(x, w, 1e-6)
torch.cuda.synchronize()

out = rmsnorm_ext.rmsnorm(x, w, 1e-6)
torch.cuda.synchronize()
