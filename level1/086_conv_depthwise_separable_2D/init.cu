#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int64_t kK = 3;
constexpr int64_t kPad = 1;
constexpr int THREADS = 256;

__global__ void dsconv2d_086_depthwise_kernel(
    const float* __restrict__ X,
    const float* __restrict__ Wt,
    float* __restrict__ Y,
    int64_t B,
    int64_t C,
    int64_t H,
    int64_t Wd)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= B * C * H * Wd) {
        return;
    }
    const int64_t wi = idx % Wd;
    int64_t t = idx / Wd;
    const int64_t hi = t % H;
    t /= H;
    const int64_t c = t % C;
    const int64_t b = t / C;

    const float* xp = X + (b * C + c) * H * Wd;
    const float* wp = Wt + c * kK * kK;
    float acc = 0.0f;
    for (int64_t kh = 0; kh < kK; ++kh) {
        const int64_t hh = hi - kPad + kh;
        if (hh < 0 || hh >= H) {
            continue;
        }
        for (int64_t kw = 0; kw < kK; ++kw) {
            const int64_t ww = wi - kPad + kw;
            if (ww >= 0 && ww < Wd) {
                acc += xp[hh * Wd + ww] * wp[kh * kK + kw];
            }
        }
    }
    Y[idx] = acc;
}

__global__ void dsconv2d_086_pointwise_kernel(
    const float* __restrict__ X,
    const float* __restrict__ Wt,
    float* __restrict__ Y,
    int64_t B,
    int64_t Cin,
    int64_t HW,
    int64_t Cout)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= B * Cout * HW) {
        return;
    }
    const int64_t hw = idx % HW;
    const int64_t t = idx / HW;
    const int64_t co = t % Cout;
    const int64_t b = t / Cout;

    const float* xp = X + (b * Cin) * HW + hw;
    const float* wp = Wt + co * Cin;
    float acc = 0.0f;
    for (int64_t ci = 0; ci < Cin; ++ci) {
        acc += xp[ci * HW] * wp[ci];
    }
    Y[idx] = acc;
}

}  // namespace

void launch_gpu_implementation(
    void* output,
    void* X,
    void* WtDepth,
    void* WtPoint,
    int64_t B,
    int64_t Cin,
    int64_t H,
    int64_t W,
    int64_t Cout)
{
    const int64_t HW = H * W;
    float* mid = nullptr;
    cudaMalloc(&mid, static_cast<size_t>(B * Cin * HW) * sizeof(float));
    const int64_t n1 = B * Cin * HW;
    dsconv2d_086_depthwise_kernel<<<static_cast<unsigned>((n1 + THREADS - 1) / THREADS),
                              THREADS>>>(
        static_cast<const float*>(X),
        static_cast<const float*>(WtDepth),
        mid, B, Cin, H, W);
    const int64_t n2 = B * Cout * HW;
    dsconv2d_086_pointwise_kernel<<<static_cast<unsigned>((n2 + THREADS - 1) / THREADS),
                              THREADS>>>(
        mid,
        static_cast<const float*>(WtPoint),
        static_cast<float*>(output),
        B, Cin, HW, Cout);
    cudaFree(mid);
}
