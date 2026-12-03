#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int THREADS = 256;

__global__ void argmax_kernel(
    const float* __restrict__ X,
    int64_t* __restrict__ Y,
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

    float best = -INFINITY;
    int64_t best_i = 0;
    for (int64_t i = 0; i < D1; ++i) {
        const float v = x[i * D2];
        if (v > best) {
            best = v;
            best_i = i;
        }
    }
    Y[idx] = best_i;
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
    argmax_kernel<<<grid, THREADS>>>(
        static_cast<const float*>(X),
        static_cast<int64_t*>(output),
        B, D1, D2);
}
