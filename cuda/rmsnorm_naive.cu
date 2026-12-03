#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// Deliberately UNFUSED baseline: 3 separate kernels, mirroring the naive
// PyTorch version's separate ops. Step 1 writes a full-size x^2
// intermediate to global memory and step 3 reads x again from scratch --
// exactly the extra memory round trips the fused kernel (rmsnorm_cuda_kernel.cu)
// avoids by keeping everything in one pass.

template <typename scalar_t>
__global__ void square_kernel(const scalar_t* __restrict__ x, scalar_t* __restrict__ x_sq, int64_t numel) {
    int64_t idx = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
    if (idx < numel) {
        float v = static_cast<float>(x[idx]);
        x_sq[idx] = static_cast<scalar_t>(v * v);
    }
}

template <typename scalar_t>
__global__ void row_sum_kernel(const scalar_t* __restrict__ x_sq, float* __restrict__ sumsq, int n_cols) {
    int row = blockIdx.x;
    const scalar_t* row_ptr = x_sq + (size_t)row * n_cols;

    float partial = 0.0f;
    for (int col = threadIdx.x; col < n_cols; col += blockDim.x) {
        partial += static_cast<float>(row_ptr[col]);
    }
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xffffffff, partial, offset);
    }
    __shared__ float warp_sums[32];
    int warp_id = threadIdx.x / warpSize;
    int lane = threadIdx.x % warpSize;
    if (lane == 0) warp_sums[warp_id] = partial;
    __syncthreads();
    if (threadIdx.x == 0) {
        int num_warps = (blockDim.x + warpSize - 1) / warpSize;
        float total = 0.0f;
        for (int i = 0; i < num_warps; i++) total += warp_sums[i];
        sumsq[row] = total;
    }
}

template <typename scalar_t>
__global__ void rescale_kernel(const scalar_t* __restrict__ x, const scalar_t* __restrict__ w,
                                const float* __restrict__ sumsq, scalar_t* __restrict__ out,
                                int n_cols, float eps) {
    int row = blockIdx.x;
    const scalar_t* x_row = x + (size_t)row * n_cols;
    scalar_t* out_row = out + (size_t)row * n_cols;
    float rms = sqrtf(sumsq[row] / n_cols + eps);
    for (int col = threadIdx.x; col < n_cols; col += blockDim.x) {
        float v = static_cast<float>(x_row[col]);
        float wv = static_cast<float>(w[col]);
        out_row[col] = static_cast<scalar_t>((v / rms) * wv);
    }
}

torch::Tensor rmsnorm_cuda_naive(torch::Tensor x, torch::Tensor w, double eps) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(w.is_cuda(), "w must be a CUDA tensor");
    TORCH_CHECK(x.dim() == 2, "x must be 2D (rows, cols)");

    int n_rows = x.size(0);
    int n_cols = x.size(1);
    int64_t numel = x.numel();

    auto x_sq = torch::empty_like(x);
    auto sumsq = torch::empty({n_rows}, x.options().dtype(torch::kFloat32));
    auto out = torch::empty_like(x);

    const int threads_ew = 256;
    const int64_t blocks_ew = (numel + threads_ew - 1) / threads_ew;
    const int threads_row = 256;

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(x.scalar_type(), "rmsnorm_cuda_naive", ([&] {
        square_kernel<scalar_t><<<blocks_ew, threads_ew>>>(
            x.data_ptr<scalar_t>(), x_sq.data_ptr<scalar_t>(), numel);

        row_sum_kernel<scalar_t><<<n_rows, threads_row>>>(
            x_sq.data_ptr<scalar_t>(), sumsq.data_ptr<float>(), n_cols);

        rescale_kernel<scalar_t><<<n_rows, threads_row>>>(
            x.data_ptr<scalar_t>(), w.data_ptr<scalar_t>(), sumsq.data_ptr<float>(),
            out.data_ptr<scalar_t>(), n_cols, static_cast<float>(eps));
    }));

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rmsnorm_naive", &rmsnorm_cuda_naive, "Unfused 3-kernel RMSNorm baseline (CUDA)");
}
