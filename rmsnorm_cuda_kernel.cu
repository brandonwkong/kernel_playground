#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

// One CUDA block per row. Threads in a block cooperate to reduce that row
// to a single RMS value, then every thread writes back its slice of the
// rescaled, weighted row. Everything happens in one kernel launch, one
// pass over memory -- no intermediate tensors, unlike the naive PyTorch
// version (several separate ops, several kernel launches, several trips
// to memory).
template <typename scalar_t>
__global__ void rmsnorm_kernel(
    const scalar_t* __restrict__ x,
    const scalar_t* __restrict__ w,
    scalar_t* __restrict__ out,
    int n_cols,
    float eps) {

    int row = blockIdx.x;
    const scalar_t* x_row = x + (size_t)row * n_cols;
    scalar_t* out_row = out + (size_t)row * n_cols;

    // Each thread strides across the row, accumulating its own partial sum
    // of squares in a register. Adjacent threads read adjacent memory
    // addresses each step (coalesced access) -- the GPU can service the
    // whole warp's loads in one memory transaction instead of 32.
    float partial = 0.0f;
    for (int col = threadIdx.x; col < n_cols; col += blockDim.x) {
        float v = static_cast<float>(x_row[col]);
        partial += v * v;
    }

    // Warp-level reduction: each warp (32 threads) folds its 32 partial
    // sums down to 1, using register-to-register shuffles -- no shared
    // memory needed for this part, so it's effectively free.
    for (int offset = warpSize / 2; offset > 0; offset >>= 1) {
        partial += __shfl_down_sync(0xffffffff, partial, offset);
    }

    // Lane 0 of each warp now holds that warp's sum. Combine across warps
    // via shared memory -- the "tree reduction" step.
    __shared__ float warp_sums[32];  // up to 1024 threads/block = 32 warps
    int warp_id = threadIdx.x / warpSize;
    int lane = threadIdx.x % warpSize;
    if (lane == 0) {
        warp_sums[warp_id] = partial;
    }
    __syncthreads();

    __shared__ float rms;
    if (threadIdx.x == 0) {
        int num_warps = (blockDim.x + warpSize - 1) / warpSize;
        float total = 0.0f;
        for (int i = 0; i < num_warps; i++) total += warp_sums[i];
        rms = sqrtf(total / n_cols + eps);
    }
    __syncthreads();

    // Fused rescale + weight multiply + write-back, same kernel, same pass.
    for (int col = threadIdx.x; col < n_cols; col += blockDim.x) {
        float v = static_cast<float>(x_row[col]);
        float wv = static_cast<float>(w[col]);
        out_row[col] = static_cast<scalar_t>((v / rms) * wv);
    }
}

torch::Tensor rmsnorm_cuda(torch::Tensor x, torch::Tensor w, double eps) {
    TORCH_CHECK(x.is_cuda(), "x must be a CUDA tensor");
    TORCH_CHECK(w.is_cuda(), "w must be a CUDA tensor");
    TORCH_CHECK(x.dim() == 2, "x must be 2D (rows, cols)");
    TORCH_CHECK(x.size(1) == w.size(0), "x cols must match w length");

    auto out = torch::empty_like(x);
    int n_rows = x.size(0);
    int n_cols = x.size(1);

    const int threads = 256;
    const dim3 grid(n_rows);

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(x.scalar_type(), "rmsnorm_cuda", ([&] {
        rmsnorm_kernel<scalar_t><<<grid, threads>>>(
            x.data_ptr<scalar_t>(),
            w.data_ptr<scalar_t>(),
            out.data_ptr<scalar_t>(),
            n_cols,
            static_cast<float>(eps));
    }));

    return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rmsnorm", &rmsnorm_cuda, "Fused RMSNorm (CUDA)");
}
