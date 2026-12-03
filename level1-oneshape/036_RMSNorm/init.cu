#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int THREADS = 256;

__global__ void rms_norm_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int64_t C,
    int64_t HW,
    int64_t n,
    float eps)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n) {
        return;
    }
    const int64_t b = idx / HW;
    const int64_t hw = idx % HW;
    const int64_t base = b * C * HW + hw;

    double sq = 0.0;
    for (int64_t c = 0; c < C; ++c) {
        const float v = X[base + c * HW];
        sq += static_cast<double>(v) * v;
    }
    const float rms =
        static_cast<float>(sqrt(sq / static_cast<double>(C) + eps));
    const float inv = 1.0f / rms;
    for (int64_t c = 0; c < C; ++c) {
        const int64_t off = base + c * HW;
        Y[off] = X[off] * inv;
    }
}

}  // namespace

void launch_gpu_implementation(
    void* output,
    void* X,
    int64_t B,
    int64_t C,
    int64_t H,
    int64_t W,
    float eps)
{
    const int64_t HW = H * W;
    const int64_t n = B * HW;
    const dim3 grid(static_cast<unsigned>((n + THREADS - 1) / THREADS));
    rms_norm_kernel<<<grid, THREADS>>>(
        static_cast<const float*>(X),
        static_cast<float*>(output),
        C, HW, n, eps);
}
