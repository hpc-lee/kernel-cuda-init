#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int THREADS = 256;

__global__ void group_norm_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int64_t BG,
    int64_t group_size,
    float eps)
{
    __shared__ double s_sum[THREADS];
    __shared__ double s_sq[THREADS];
    __shared__ float s_mean;
    __shared__ float s_inv;

    const int64_t bg = blockIdx.x;
    const int tid = threadIdx.x;
    const float* x = X + bg * group_size;
    float* y = Y + bg * group_size;

    double sum = 0.0;
    double sq = 0.0;
    for (int64_t e = tid; e < group_size; e += THREADS) {
        const float v = x[e];
        sum += v;
        sq += static_cast<double>(v) * v;
    }
    s_sum[tid] = sum;
    s_sq[tid] = sq;
    __syncthreads();
    for (int s = THREADS / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_sq[tid] += s_sq[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const double mean = s_sum[0] / group_size;
        double var = s_sq[0] / group_size - mean * mean;
        if (var < 0.0) {
            var = 0.0;
        }
        s_mean = static_cast<float>(mean);
        s_inv = static_cast<float>(1.0 / sqrt(var + eps));
    }
    __syncthreads();

    const float mean = s_mean;
    const float inv = s_inv;
    for (int64_t e = tid; e < group_size; e += THREADS) {
        y[e] = (x[e] - mean) * inv;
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
    int64_t groups,
    float eps)
{
    const int64_t HW = H * W;
    const int64_t group_size = (C / groups) * HW;
    const int64_t BG = B * groups;
    group_norm_kernel<<<static_cast<unsigned>(BG), THREADS>>>(
        static_cast<const float*>(X),
        static_cast<float*>(output),
        BG, group_size, eps);
}
