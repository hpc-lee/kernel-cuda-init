#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int THREADS = 128;

__device__ double g_triplet_sum;

__global__ void triplet_reset_kernel()
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        g_triplet_sum = 0.0;
    }
}

__global__ void triplet_kernel(
    const float* __restrict__ A,
    const float* __restrict__ P,
    const float* __restrict__ N,
    int64_t rows,
    int64_t cols,
    float margin,
    float eps)
{
    const int64_t row =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    const float* a = A + row * cols;
    const float* p = P + row * cols;
    const float* n = N + row * cols;

    double sq_ap = 0.0;
    double sq_an = 0.0;
    for (int64_t i = 0; i < cols; ++i) {
        const double dap = static_cast<double>(a[i]) - p[i] + eps;
        const double dan = static_cast<double>(a[i]) - n[i] + eps;
        sq_ap += dap * dap;
        sq_an += dan * dan;
    }
    double loss = sqrt(sq_ap) - sqrt(sq_an) + margin;
    if (loss < 0.0) {
        loss = 0.0;
    }
    atomicAdd(&g_triplet_sum, loss);
}

__global__ void triplet_finalize_kernel(float* out, double rows)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out[0] = static_cast<float>(g_triplet_sum / rows);
    }
}

}  // namespace

void launch_gpu_implementation(
    void* output,
    void* A,
    void* P,
    void* N,
    int64_t rows,
    int64_t cols,
    float margin,
    float eps)
{
    triplet_reset_kernel<<<1, 1>>>();
    triplet_kernel<<<static_cast<unsigned>((rows + THREADS - 1) / THREADS),
                     THREADS>>>(
        static_cast<const float*>(A),
        static_cast<const float*>(P),
        static_cast<const float*>(N),
        rows, cols, margin, eps);
    triplet_finalize_kernel<<<1, 1>>>(
        static_cast<float*>(output),
        static_cast<double>(rows));
}
