#include <cstdint>
#include <cuda_runtime.h>

namespace {

__global__ void leaky_relu_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    float negative_slope,
    int64_t n)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float v = X[idx];
        Y[idx] = v > 0.0f ? v : negative_slope * v;
    }
}

}  // namespace

void launch_gpu_implementation(
    void* output,
    void* X,
    float negative_slope,
    int64_t M,
    int64_t N)
{
    const int64_t n = M * N;
    constexpr int THREADS = 256;
    const dim3 grid(static_cast<unsigned>((n + THREADS - 1) / THREADS));
    leaky_relu_kernel<<<grid, THREADS>>>(
        static_cast<const float*>(X),
        static_cast<float*>(output),
        negative_slope,
        n);
}
