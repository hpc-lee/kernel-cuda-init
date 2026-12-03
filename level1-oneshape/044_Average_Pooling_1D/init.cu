#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int64_t kKernel = 8;
constexpr int64_t kStride = 1;
constexpr int64_t kPad = 4;
constexpr int THREADS = 256;

__global__ void avg_pool1d_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int64_t B,
    int64_t C,
    int64_t L,
    int64_t Lout)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= B * C * Lout) {
        return;
    }
    const int64_t o = idx % Lout;
    const int64_t bc = idx / Lout;
    const float* x = X + bc * L;

    float s = 0.0f;
    for (int64_t kk = 0; kk < kKernel; ++kk) {
        const int64_t i = o * kStride - kPad + kk;
        if (i >= 0 && i < L) {
            s += x[i];
        }
    }
    Y[idx] = s / static_cast<float>(kKernel);
}

}  // namespace

void launch_gpu_implementation(
    void* output,
    void* X,
    int64_t B,
    int64_t C,
    int64_t L)
{
    const int64_t Lout = (L + 2 * kPad - kKernel) / kStride + 1;
    const int64_t n = B * C * Lout;
    const dim3 grid(static_cast<unsigned>((n + THREADS - 1) / THREADS));
    avg_pool1d_kernel<<<grid, THREADS>>>(
        static_cast<const float*>(X),
        static_cast<float*>(output),
        B, C, L, Lout);
}
