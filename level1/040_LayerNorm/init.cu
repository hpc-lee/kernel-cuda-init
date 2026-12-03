#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int THREADS = 256;

__global__ void layer_norm_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int64_t rows,
    int64_t cols,
    float eps)
{
    __shared__ double s_sum[THREADS];
    __shared__ double s_sq[THREADS];
    __shared__ float s_mean;
    __shared__ float s_inv;

    const int64_t row = blockIdx.x;
    const float* x = X + row * cols;
    float* y = Y + row * cols;
    const int tid = threadIdx.x;

    double sum = 0.0;
    double sq = 0.0;
    for (int64_t i = tid; i < cols; i += THREADS) {
        const double v = x[i];
        sum += v;
        sq += v * v;
    }
    s_sum[tid] = sum;
    s_sq[tid] = sq;
    __syncthreads();
    for (int st = THREADS / 2; st > 0; st >>= 1) {
        if (tid < st) {
            s_sum[tid] += s_sum[tid + st];
            s_sq[tid] += s_sq[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const double mean = s_sum[0] / cols;
        double var = s_sq[0] / cols - mean * mean;
        if (var < 0.0) {
            var = 0.0;
        }
        s_mean = static_cast<float>(mean);
        s_inv = static_cast<float>(1.0 / sqrt(var + eps));
    }
    __syncthreads();

    const float mean = s_mean;
    const float inv = s_inv;
    for (int64_t i = tid; i < cols; i += THREADS) {
        y[i] = (x[i] - mean) * inv;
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
    const int64_t cols = C * H * W;
    layer_norm_kernel<<<static_cast<unsigned>(B), THREADS>>>(
        static_cast<const float*>(X),
        static_cast<float*>(output),
        B, cols, eps);
}
