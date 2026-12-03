Kernel Playground
==================

Learning GPU kernel programming by optimizing RMSNorm, step by step:
plain PyTorch -> PyTorch's native op -> Triton -> custom CUDA kernel,
each one benchmarked and checked for correctness.

Files
-----
- `benchmark.py` - times naive vs. native vs. `torch.compile` RMSNorm
- `triton/softmax_tutorial.py` - official Triton tutorial (warm-up exercise)
- `triton/rmsnorm.py` - RMSNorm written from scratch in Triton
- `cuda/rmsnorm_fused.cu` + `rmsnorm_fused_bench.py` + `rmsnorm_fused_profile.py` - fused CUDA kernel
- `cuda/rmsnorm_naive.cu` + `rmsnorm_naive_bench.py` + `rmsnorm_naive_profile.py` - unfused 3-kernel CUDA baseline, for comparison
- `cuda/ncu_fused_output.txt` / `ncu_naive_output.txt` - Nsight Compute profiler output

Result
------
Custom CUDA RMSNorm kernel vs. PyTorch, on an RTX 4070 Laptop GPU:

- 1.4x faster than PyTorch's native `F.rms_norm` at 1024x16384
- 3.5x faster than naive PyTorch at the same shape
- 86% of peak DRAM bandwidth, 94% occupancy (Nsight Compute, at 2048x4096)
- Fusing 3 kernels into 1 cut duration from 545us to 228us at 2048x4096
