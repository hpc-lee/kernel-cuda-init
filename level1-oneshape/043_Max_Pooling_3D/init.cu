#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int64_t kKernel = 3;
constexpr int64_t kStride = 2;
constexpr int64_t kPad = 1;
constexpr int64_t kDilation = 3;
constexpr int THREADS = 256;

__global__ void max_pool3d_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int64_t B,
    int64_t C,
    int64_t D,
    int64_t H,
    int64_t W,
    int64_t Do,
    int64_t Ho,
    int64_t Wo)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= B * C * Do * Ho * Wo) {
        return;
    }
    const int64_t wo = idx % Wo;
    int64_t t = idx / Wo;
    const int64_t ho = t % Ho;
    t /= Ho;
    const int64_t do_ = t % Do;
    const int64_t bc = t / Do;

    const float* x = X + bc * D * H * W;
    float m = -INFINITY;
    for (int64_t kd = 0; kd < kKernel; ++kd) {
        const int64_t di = do_ * kStride - kPad + kd * kDilation;
        if (di < 0 || di >= D) {
            continue;
        }
        for (int64_t kh = 0; kh < kKernel; ++kh) {
            const int64_t hi = ho * kStride - kPad + kh * kDilation;
            if (hi < 0 || hi >= H) {
                continue;
            }
            for (int64_t kw = 0; kw < kKernel; ++kw) {
                const int64_t wi = wo * kStride - kPad + kw * kDilation;
                if (wi >= 0 && wi < W) {
                    m = fmaxf(m, x[(di * H + hi) * W + wi]);
                }
            }
        }
    }
    Y[idx] = m;
}

}  // namespace

void launch_gpu_implementation(
    void* output,
    void* X,
    int64_t B,
    int64_t C,
    int64_t D,
    int64_t H,
    int64_t W)
{
    const int64_t Do =
        (D + 2 * kPad - kDilation * (kKernel - 1) - 1) / kStride + 1;
    const int64_t Ho =
        (H + 2 * kPad - kDilation * (kKernel - 1) - 1) / kStride + 1;
    const int64_t Wo =
        (W + 2 * kPad - kDilation * (kKernel - 1) - 1) / kStride + 1;
    const int64_t n = B * C * Do * Ho * Wo;
    const dim3 grid(static_cast<unsigned>((n + THREADS - 1) / THREADS));
    max_pool3d_kernel<<<grid, THREADS>>>(
        static_cast<const float*>(X),
        static_cast<float*>(output),
        B, C, D, H, W, Do, Ho, Wo);
}
