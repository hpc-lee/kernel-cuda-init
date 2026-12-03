#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int THREADS = 256;

__global__ void l1_norm_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int64_t rows,
    int64_t cols)
{
    __shared__ double buf[THREADS];
    __shared__ float row_mean;

    const int64_t row = blockIdx.x;
    const float* x = X + row * cols;
    float* y = Y + row * cols;
    const int tid = threadIdx.x;

    double s = 0.0;
    for (int64_t i = tid; i < cols; i += THREADS) {
        s += fabs(static_cast<double>(x[i]));
    }
    buf[tid] = s;
    __syncthreads();
    for (int st = THREADS / 2; st > 0; st >>= 1) {
        if (tid < st) {
            buf[tid] += buf[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        row_mean = static_cast<float>(buf[0] /cols);
    }
    __syncthreads();

    const float inv = 1.0f / row_mean;
    for (int64_t i = tid; i < cols; i += THREADS) {
        y[i] = x[i] * inv;
    }
}

}  // namespace

void launch_gpu_implementation(
    void* output,
    void* X,
    int64_t rows,
    int64_t cols)
{
    l1_norm_kernel<<<static_cast<unsigned>(rows), THREADS>>>(
        static_cast<const float*>(X),
        static_cast<float*>(output),
        rows, cols);
}
