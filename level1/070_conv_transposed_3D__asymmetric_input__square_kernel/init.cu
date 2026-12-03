#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int64_t kKD = 3;
constexpr int64_t kKH = 3;
constexpr int64_t kKW = 3;
constexpr int64_t kStrideD = 1;
constexpr int64_t kStrideH = 1;
constexpr int64_t kStrideW = 1;
constexpr int64_t kPadD = 0;
constexpr int64_t kPadH = 0;
constexpr int64_t kPadW = 0;
constexpr int64_t kOpadD = 0;
constexpr int64_t kOpadH = 0;
constexpr int64_t kOpadW = 0;
constexpr int64_t kDilationD = 1;
constexpr int64_t kDilationH = 1;
constexpr int64_t kDilationW = 1;
constexpr int64_t kGroups = 1;
constexpr int THREADS = 256;

__global__ void tconv3d_070_kernel(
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
    const int64_t cout_per = Cout / kGroups;
    const int64_t g = co / cout_per;
    const int64_t co_local = co - g * cout_per;

    float acc = 0.0f;
    for (int64_t ci = 0; ci < cin_per; ++ci) {
        const int64_t ic = g * cin_per + ci;
        const float* xp = X + (b * Cin + ic) * D * H * Wd;
        const float* wp = Wt + (ic * cout_per + co_local) * kKD * kKH * kKW;
        for (int64_t kd = 0; kd < kKD; ++kd) {
            const int64_t nd = do_ + kPadD - kd * kDilationD;
            if (nd < 0 || nd % kStrideD != 0) {
                continue;
            }
            const int64_t di = nd / kStrideD;
            if (di >= D) {
                continue;
            }
            for (int64_t kh = 0; kh < kKH; ++kh) {
                const int64_t nh = ho + kPadH - kh * kDilationH;
                if (nh < 0 || nh % kStrideH != 0) {
                    continue;
                }
                const int64_t hi = nh / kStrideH;
                if (hi >= H) {
                    continue;
                }
                const float* xr = xp + (di * H + hi) * Wd;
                for (int64_t kw = 0; kw < kKW; ++kw) {
                    const int64_t nw = wo + kPadW - kw * kDilationW;
                    if (nw < 0 || nw % kStrideW != 0) {
                        continue;
                    }
                    const int64_t wi = nw / kStrideW;
                    if (wi < Wd) {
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
    const int64_t Do =
        (D - 1) * kStrideD - 2 * kPadD + kDilationD * (kKD - 1) + kOpadD + 1;
    const int64_t Ho =
        (H - 1) * kStrideH - 2 * kPadH + kDilationH * (kKH - 1) + kOpadH + 1;
    const int64_t Wo =
        (W - 1) * kStrideW - 2 * kPadW + kDilationW * (kKW - 1) + kOpadW + 1;
    const int64_t n = B * Cout * Do * Ho * Wo;
    const dim3 grid(static_cast<unsigned>((n + THREADS - 1) / THREADS));
    tconv3d_070_kernel<<<grid, THREADS>>>(
        static_cast<const float*>(X),
        static_cast<const float*>(Wt),
        static_cast<float*>(output),
        B, Cin, D, H, W, Cout, Do, Ho, Wo);
}
