#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int THREADS = 256;

__device__ double g_huber_sum;

__global__ void huber_reset_kernel()
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        g_huber_sum = 0.0;
    }
}

__global__ void huber_reduce_kernel(
    const float* __restrict__ P,
    const float* __restrict__ T,
    int64_t n)
{
    __shared__ double buf[THREADS];

    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    double s = 0.0;
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < n; i += stride) {
        const double d = static_cast<double>(P[i]) - T[i];
        const double ad = fabs(d);
        s += ad < 1.0 ? 0.5 * d * d : ad - 0.5;
    }
    buf[threadIdx.x] = s;
    __syncthreads();
    for (int st = THREADS / 2; st > 0; st >>= 1) {
        if (threadIdx.x < st) {
            buf[threadIdx.x] += buf[threadIdx.x + st];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicAdd(&g_huber_sum, buf[0]);
    }
}

__global__ void huber_finalize_kernel(float* out, double n)
{
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out[0] = static_cast<float>(g_huber_sum / n);
    }
}

}  // namespace

void launch_gpu_implementation(
    void* output,
    void* P,
    void* T,
    int64_t n)
{
    const int blocks =
        static_cast<int>((n + THREADS - 1) / THREADS) < 65535
            ? static_cast<int>((n + THREADS - 1) / THREADS)
            : 65535;
    huber_reset_kernel<<<1, 1>>>();
    huber_reduce_kernel<<<blocks, THREADS>>>(
        static_cast<const float*>(P),
        static_cast<const float*>(T),
        n);
    huber_finalize_kernel<<<1, 1>>>(
        static_cast<float*>(output),
        static_cast<double>(n));
}
