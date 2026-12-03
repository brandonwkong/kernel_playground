Kernel Playground
==================

Learning GPU kernel programming by optimizing RMSNorm, step by step:
plain PyTorch -> PyTorch's native op -> Triton -> custom CUDA kernel,
each one benchmarked and checked for correctness.

Files
-----
- `benchmark.py` - times naive vs. native vs. `torch.compile` RMSNorm
- `triton_softmax_tutorial.py` - official Triton tutorial (warm-up exercise)
- `triton_rmsnorm.py` - RMSNorm written from scratch in Triton
- `rmsnorm_cuda_kernel.cu` / `rmsnorm_cuda_bench.py` - fused CUDA kernel
- `rmsnorm_cuda_naive_kernel.cu` / `rmsnorm_cuda_naive_bench.py` - unfused 3-kernel CUDA baseline, for comparison
- `ncu_output.txt` / `ncu_naive_output.txt` - Nsight Compute profiler output

Result
------
Custom CUDA RMSNorm kernel vs. PyTorch, on an RTX 4070 Laptop GPU:

- 1.4x faster than PyTorch's native `F.rms_norm` at 1024x16384
- 3.5x faster than naive PyTorch at the same shape
- 86% of peak DRAM bandwidth, 94% occupancy (Nsight Compute, at 2048x4096)
- Fusing 3 kernels into 1 cut duration from 545us to 228us at 2048x4096
