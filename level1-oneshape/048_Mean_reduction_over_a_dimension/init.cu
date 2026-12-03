#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int THREADS = 256;

__global__ void mean_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int64_t B,
    int64_t D1,
    int64_t D2)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= B * D2) {
        return;
    }
    const int64_t b = idx / D2;
    const int64_t j = idx % D2;
    const float* x = X + b * D1 * D2 + j;

    double acc = 0.0;
    for (int64_t i = 0; i < D1; ++i) {
        acc += x[i * D2];
    }
    Y[idx] = static_cast<float>(acc / static_cast<double>(D1));
}

}  // namespace

void launch_gpu_implementation(
    void* output,
    void* X,
    int64_t B,
    int64_t D1,
    int64_t D2)
{
    const int64_t n = B * D2;
    const dim3 grid(static_cast<unsigned>((n + THREADS - 1) / THREADS));
    mean_kernel<<<grid, THREADS>>>(
        static_cast<const float*>(X),
        static_cast<float*>(output),
        B, D1, D2);
}
