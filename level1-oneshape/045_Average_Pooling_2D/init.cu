#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int64_t kKernel = 11;
constexpr int64_t kStride = 11;
constexpr int64_t kPad = 0;
constexpr int THREADS = 256;

__global__ void avg_pool2d_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int64_t B,
    int64_t C,
    int64_t H,
    int64_t W,
    int64_t Ho,
    int64_t Wo)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= B * C * Ho * Wo) {
        return;
    }
    const int64_t wo = idx % Wo;
    const int64_t t = idx / Wo;
    const int64_t ho = t % Ho;
    const int64_t bc = t / Ho;

    float s = 0.0f;
    for (int64_t kh = 0; kh < kKernel; ++kh) {
        const int64_t hi = ho * kStride - kPad + kh;
        if (hi < 0 || hi >= H) {
            continue;
        }
        for (int64_t kw = 0; kw < kKernel; ++kw) {
            const int64_t wi = wo * kStride - kPad + kw;
            if (wi >= 0 && wi < W) {
                s += X[(bc * H + hi) * W + wi];
            }
        }
    }
    Y[idx] = s / static_cast<float>(kKernel * kKernel);
}

}  // namespace

void launch_gpu_implementation(
    void* output,
    void* X,
    int64_t B,
    int64_t C,
    int64_t H,
    int64_t W)
{
    const int64_t Ho = (H + 2 * kPad - kKernel) / kStride + 1;
    const int64_t Wo = (W + 2 * kPad - kKernel) / kStride + 1;
    const int64_t n = B * C * Ho * Wo;
    const dim3 grid(static_cast<unsigned>((n + THREADS - 1) / THREADS));
    avg_pool2d_kernel<<<grid, THREADS>>>(
        static_cast<const float*>(X),
        static_cast<float*>(output),
        B, C, H, W, Ho, Wo);
}
