#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int THREADS = 256;

__device__ double g_ce_sum;

__global__ void ce_reset_kernel()
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        g_ce_sum = 0.0;
    }
}

__global__ void ce_kernel(
    const float* __restrict__ X,
    const int64_t* __restrict__ T,
    int64_t rows,
    int64_t cols)
{
    __shared__ float buf[THREADS];
    __shared__ float row_max;
    __shared__ float row_sum;

    const int64_t row = blockIdx.x;
    const float* x = X + row * cols;
    const int tid = threadIdx.x;

    float m = -INFINITY;
    for (int64_t i = tid; i < cols; i += THREADS) {
        m = fmaxf(m, x[i]);
    }
    buf[tid] = m;
    __syncthreads();
    for (int st = THREADS / 2; st > 0; st >>= 1) {
        if (tid < st) {
            buf[tid] = fmaxf(buf[tid], buf[tid + st]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        row_max = buf[0];
    }
    __syncthreads();

    float s = 0.0f;
    for (int64_t i = tid; i < cols; i += THREADS) {
        s += expf(x[i] - row_max);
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
        row_sum = buf[0];
    }
    __syncthreads();

    if (tid == 0) {
        const double loss = static_cast<double>(row_max) +
                            log(static_cast<double>(row_sum)) -
                            static_cast<double>(x[T[row]]);
        atomicAdd(&g_ce_sum, loss);
    }
}

__global__ void ce_finalize_kernel(float* out, double rows)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out[0] = static_cast<float>(g_ce_sum / rows);
    }
}

}  // namespace

void launch_gpu_implementation(
    void* output,
    void* X,
    void* T,
    int64_t rows,
    int64_t cols)
{
    ce_reset_kernel<<<1, 1>>>();
    ce_kernel<<<static_cast<unsigned>(rows), THREADS>>>(
        static_cast<const float*>(X),
        static_cast<const int64_t*>(T),
        rows, cols);
    ce_finalize_kernel<<<1, 1>>>(
        static_cast<float*>(output),
        static_cast<double>(rows));
}
