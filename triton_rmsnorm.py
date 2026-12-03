"""
RMSNorm in Triton, written from scratch.

Same skeleton as the fused softmax tutorial:
  grid-stride loop over rows -> load row (masked) -> reduce to a scalar
  -> rescale the row -> store (masked)

Difference from softmax: one reduction instead of two (sum of squares,
no max-stabilization needed), and an extra load for the per-column
weight vector w before the final store.
"""

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

DEVICE = triton.runtime.driver.active.get_active_torch_device()
EPS = 1e-6


@triton.jit
def rmsnorm_kernel(output_ptr, input_ptr, weight_ptr,
                    input_row_stride, output_row_stride,
                    n_rows, n_cols, eps,
                    BLOCK_SIZE: tl.constexpr):
    row_start = tl.program_id(0)
    row_step = tl.num_programs(0)
    for row_idx in tl.range(row_start, n_rows, row_step):
        row_start_ptr = input_ptr + row_idx * input_row_stride
        col_offsets = tl.arange(0, BLOCK_SIZE)
        input_ptrs = row_start_ptr + col_offsets
        mask = col_offsets < n_cols

        # padding -> 0, because 0^2 = 0 contributes nothing to a sum of squares
        # (softmax used -inf here because its next op was a max, not a sum)
        row = tl.load(input_ptrs, mask=mask, other=0.0).to(tl.float32)

        # one reduction: sum of squares, then mean over the REAL row length
        # (n_cols, not BLOCK_SIZE -- BLOCK_SIZE is rounded up to a power of 2
        # and would silently under-count the mean on non-power-of-2 rows)
        sum_sq = tl.sum(row * row, axis=0)
        rms = tl.sqrt(sum_sq / n_cols + eps)

        weight = tl.load(weight_ptr + col_offsets, mask=mask, other=0.0).to(tl.float32)
        output = (row / rms) * weight

        output_row_start_ptr = output_ptr + row_idx * output_row_stride
        output_ptrs = output_row_start_ptr + col_offsets
        tl.store(output_ptrs, output, mask=mask)


def rmsnorm_triton(x: torch.Tensor, w: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    n_rows, n_cols = x.shape
    y = torch.empty_like(x)
    BLOCK_SIZE = triton.next_power_of_2(n_cols)
    num_programs = min(n_rows, 128)
    rmsnorm_kernel[(num_programs, 1, 1)](
        y, x, w, x.stride(0), y.stride(0), n_rows, n_cols, eps, BLOCK_SIZE=BLOCK_SIZE
    )
    return y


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
    print(f"GPU: {torch.cuda.get_device_name(0)}\n")

    # Correctness first -- deliberately includes a NON-power-of-2 shape (3000
    # columns). BLOCK_SIZE will round up to 4096 for that row, so this is the
    # test that would have caught the n_cols-vs-BLOCK_SIZE bug if we'd gotten
    # it wrong.
    print("Correctness checks:")
    for rows, cols in [(256, 1024), (2048, 4096), (37, 3000)]:
        x = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        w = torch.randn(cols, device="cuda", dtype=torch.float32)
        ref = rmsnorm_native(x, w)
        got = rmsnorm_triton(x, w)
        ok = torch.allclose(got, ref, atol=1e-2, rtol=1e-2)
        max_err = (got - ref).abs().max().item()
        print(f"  shape {str((rows, cols)):>12}: {'PASS' if ok else 'FAIL'}  (max err {max_err:.2e})")
        assert ok, f"Triton RMSNorm wrong at shape {(rows, cols)}"

    print("\nBenchmark (dtype=float32):")
    print(f"{'shape':>14} {'naive_us':>10} {'native_us':>10} {'triton_us':>10} {'triton_GB/s':>12}")
    print("-" * 62)
    for rows, cols in [(256, 1024), (2048, 4096), (4096, 8192), (1024, 16384)]:
        x = torch.randn(rows, cols, device="cuda", dtype=torch.float32)
        w = torch.randn(cols, device="cuda", dtype=torch.float32)

        t_naive = bench_us(rmsnorm_naive, x, w)
        t_native = bench_us(rmsnorm_native, x, w)
        t_triton = bench_us(rmsnorm_triton, x, w)

        nbytes = (rows * cols + cols + rows * cols) * x.element_size()
        gbs = nbytes / (t_triton * 1e-6) / 1e9

        print(f"{str((rows, cols)):>14} {t_naive:>10.1f} {t_native:>10.1f} {t_triton:>10.1f} {gbs:>12.0f}")
