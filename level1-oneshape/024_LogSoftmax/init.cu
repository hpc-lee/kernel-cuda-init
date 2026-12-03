#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int THREADS = 256;

__global__ void log_softmax_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int64_t rows,
    int64_t cols)
{
    __shared__ float buf[THREADS];
    __shared__ float row_max;
    __shared__ float row_sum;

    const int64_t row = blockIdx.x;
    const float* x = X + row * cols;
    float* y = Y + row * cols;
    const int tid = threadIdx.x;

    float v = -INFINITY;
    for (int64_t i = tid; i < cols; i += THREADS) {
        v = fmaxf(v, x[i]);
    }
    buf[tid] = v;
    __syncthreads();
    for (int s = THREADS / 2; s > 0; s >>= 1) {
        if (tid < s) {
            buf[tid] = fmaxf(buf[tid], buf[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        row_max = buf[0];
    }
    __syncthreads();

    float sum = 0.0f;
    for (int64_t i = tid; i < cols; i += THREADS) {
        sum += expf(x[i] - row_max);
    }
    buf[tid] = sum;
    __syncthreads();
    for (int s = THREADS / 2; s > 0; s >>= 1) {
        if (tid < s) {
            buf[tid] += buf[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        row_sum = buf[0];
    }
    __syncthreads();

    const float shift = row_max + logf(row_sum);
    for (int64_t i = tid; i < cols; i += THREADS) {
        y[i] = x[i] - shift;
    }
}

}  // namespace

void launch_gpu_implementation(
    void* output,
    void* X,
    int64_t rows,
    int64_t cols)
{
    const dim3 grid(static_cast<unsigned>(rows));
    log_softmax_kernel<<<grid, THREADS>>>(
        static_cast<const float*>(X),
        static_cast<float*>(output),
        rows, cols);
}
