#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int64_t kK = 5;
constexpr int64_t kStride = 1;
constexpr int64_t kPad = 0;
constexpr int64_t kOpad = 0;
constexpr int64_t kDilation = 3;
constexpr int64_t kGroups = 1;
constexpr int THREADS = 256;

__global__ void tconv1d_074_kernel(
    const float* __restrict__ X,
    const float* __restrict__ Wt,
    float* __restrict__ Y,
    int64_t B,
    int64_t Cin,
    int64_t L,
    int64_t Cout,
    int64_t Lout)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= B * Cout * Lout) {
        return;
    }
    const int64_t lo = idx % Lout;
    const int64_t t = idx / Lout;
    const int64_t co = t % Cout;
    const int64_t b = t / Cout;

    const int64_t cin_per = Cin / kGroups;
    const int64_t cout_per = Cout / kGroups;
    const int64_t g = co / cout_per;
    const int64_t co_local = co - g * cout_per;

    float acc = 0.0f;
    for (int64_t ci = 0; ci < cin_per; ++ci) {
        const int64_t ic = g * cin_per + ci;
        const float* xp = X + (b * Cin + ic) * L;
        const float* wp = Wt + (ic * cout_per + co_local) * kK;
        for (int64_t kk = 0; kk < kK; ++kk) {
            const int64_t num = lo + kPad - kk * kDilation;
            if (num < 0 || num % kStride != 0) {
                continue;
            }
            const int64_t li = num / kStride;
            if (li < L) {
                acc += xp[li] * wp[kk];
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
    int64_t L,
    int64_t Cout)
{
    const int64_t Lout =
        (L - 1) * kStride - 2 * kPad + kDilation * (kK - 1) + kOpad + 1;
    const int64_t n = B * Cout * Lout;
    const dim3 grid(static_cast<unsigned>((n + THREADS - 1) / THREADS));
    tconv1d_074_kernel<<<grid, THREADS>>>(
        static_cast<const float*>(X),
        static_cast<const float*>(Wt),
        static_cast<float*>(output),
        B, Cin, L, Cout, Lout);
}
