#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int WARP = 32;
constexpr int WARPS_PER_BLOCK = 4;
constexpr int THREADS = WARP * WARPS_PER_BLOCK;
constexpr int MAX_ELEMS_PER_LANE = 32;

__global__ void sdpa_kernel(
    const float* __restrict__ Q,
    const float* __restrict__ K,
    const float* __restrict__ V,
    float* __restrict__ O,
    int64_t B,
    int64_t H,
    int64_t S,
    int64_t E,
    float scale)
{
    const int lane = threadIdx.x & (WARP - 1);
    const int warp = threadIdx.x / WARP;
    const int64_t qidx = static_cast<int64_t>(blockIdx.x) * WARPS_PER_BLOCK +
                         warp;
    if (qidx >= B * H * S) {
        return;
    }
    const int64_t bh = qidx / S;
    const int64_t q = qidx % S;
    const float* qp = Q + (bh * S + q) * E;
    const float* Kb = K + bh * S * E;
    const float* Vb = V + bh * S * E;
    float* op = O + (bh * S + q) * E;

    float qv[MAX_ELEMS_PER_LANE];
    float acc[MAX_ELEMS_PER_LANE];
    int cnt = 0;
    for (int64_t e = lane; e < E; e += WARP) {
        qv[cnt] = qp[e];
        acc[cnt] = 0.0f;
        ++cnt;
    }

    float m = -INFINITY;
    float l = 0.0f;
    for (int64_t k = 0; k < S; ++k) {
        const float* kp = Kb + k * E;
        float dot = 0.0f;
        int c = 0;
        for (int64_t e = lane; e < E; e += WARP) {
            dot += qv[c] * kp[e];
            ++c;
        }
#pragma unroll
        for (int off = WARP / 2; off > 0; off >>= 1) {
            dot += __shfl_down_sync(0xffffffffu, dot, off);
        }
        dot = __shfl_sync(0xffffffffu, dot, 0);

        const float s = dot * scale;
        const float m_new = fmaxf(m, s);
        const float alpha = expf(m - m_new);
        const float beta = expf(s - m_new);
        l = l * alpha + beta;

        const float* vp = Vb + k * E;
        int c2 = 0;
        for (int64_t e = lane; e < E; e += WARP) {
            acc[c2] = acc[c2] * alpha + beta * vp[e];
            ++c2;
        }
        m = m_new;
    }

    const float inv = 1.0f / l;
    int c3 = 0;
    for (int64_t e = lane; e < E; e += WARP) {
        op[e] = acc[c3] * inv;
        ++c3;
    }
}

}  // namespace

void launch_gpu_implementation(
    void* output,
    void* Q,
    void* K,
    void* V,
    int64_t B,
    int64_t H,
    int64_t S,
    int64_t E)
{
    const int64_t total = B * H * S;
    const dim3 grid(static_cast<unsigned>(
        (total + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK));
    const float scale = 1.0f / sqrtf(static_cast<float>(E));
    sdpa_kernel<<<grid, THREADS>>>(
        static_cast<const float*>(Q),
        static_cast<const float*>(K),
        static_cast<const float*>(V),
        static_cast<float*>(output),
        B, H, S, E, scale);
}
