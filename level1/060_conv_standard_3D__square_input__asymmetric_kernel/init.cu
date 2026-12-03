#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int64_t kKD = 3;
constexpr int64_t kKH = 5;
constexpr int64_t kKW = 7;
constexpr int64_t kStrideD = 1;
constexpr int64_t kStrideH = 1;
constexpr int64_t kStrideW = 1;
constexpr int64_t kPadD = 0;
constexpr int64_t kPadH = 0;
constexpr int64_t kPadW = 0;
constexpr int64_t kDilationD = 1;
constexpr int64_t kDilationH = 1;
constexpr int64_t kDilationW = 1;
constexpr int64_t kGroups = 1;
constexpr int THREADS = 256;

__global__ void conv3d_060_kernel(
    const float* __restrict__ X,
    const float* __restrict__ Wt,
    float* __restrict__ Y,
    int64_t B,
    int64_t Cin,
    int64_t D,
    int64_t H,
    int64_t Wd,
    int64_t Cout,
    int64_t Do,
    int64_t Ho,
    int64_t Wo)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= B * Cout * Do * Ho * Wo) {
        return;
    }
    const int64_t wo = idx % Wo;
    int64_t t = idx / Wo;
    const int64_t ho = t % Ho;
    t /= Ho;
    const int64_t do_ = t % Do;
    t /= Do;
    const int64_t co = t % Cout;
    const int64_t b = t / Cout;

    const int64_t cin_per = Cin / kGroups;
    const int64_t g = co / (Cout / kGroups);

    const int64_t x_base = (b * Cin + g * cin_per) * D * H * Wd;
    const int64_t w_base = co * cin_per * kKD * kKH * kKW;

    float acc = 0.0f;
    for (int64_t ci = 0; ci < cin_per; ++ci) {
        const float* xp = X + x_base + ci * D * H * Wd;
        const float* wp = Wt + w_base + ci * kKD * kKH * kKW;
        for (int64_t kd = 0; kd < kKD; ++kd) {
            const int64_t di = do_ * kStrideD - kPadD + kd * kDilationD;
            if (di < 0 || di >= D) {
                continue;
            }
            for (int64_t kh = 0; kh < kKH; ++kh) {
                const int64_t hi = ho * kStrideH - kPadH + kh * kDilationH;
                if (hi < 0 || hi >= H) {
                    continue;
                }
                const float* xr = xp + (di * H + hi) * Wd;
                for (int64_t kw = 0; kw < kKW; ++kw) {
                    const int64_t wi = wo * kStrideW - kPadW + kw * kDilationW;
                    if (wi >= 0 && wi < Wd) {
                        acc += xr[wi] * wp[(kd * kKH + kh) * kKW + kw];
                    }
                }
            }
        }
    }
    Y[idx] = acc;
}

}  // namespace

void launch_gpu_implementation(
    void* output,
    void* X,
    void* Wt,
    int64_t B,
    int64_t Cin,
    int64_t D,
    int64_t H,
    int64_t W,
    int64_t Cout)
{
    const int64_t Do = (D + 2 * kPadD - kDilationD * (kKD - 1) - 1) / kStrideD + 1;
    const int64_t Ho = (H + 2 * kPadH - kDilationH * (kKH - 1) - 1) / kStrideH + 1;
    const int64_t Wo = (W + 2 * kPadW - kDilationW * (kKW - 1) - 1) / kStrideW + 1;
    const int64_t n = B * Cout * Do * Ho * Wo;
    const dim3 grid(static_cast<unsigned>((n + THREADS - 1) / THREADS));
    conv3d_060_kernel<<<grid, THREADS>>>(
        static_cast<const float*>(X),
        static_cast<const float*>(Wt),
        static_cast<float*>(output),
        B, Cin, D, H, W, Cout, Do, Ho, Wo);
}
