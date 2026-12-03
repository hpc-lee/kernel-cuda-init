#include <cstdint>
#include <cuda_runtime.h>

namespace {

__global__ void new_gelu_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int64_t n)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float x = X[idx];
        Y[idx] = 0.5f * x * (1.0f + tanhf(0.79788456080286535588f *
                             (x + 0.044715f * x * x * x)));
    }
}

}  // namespace

void launch_gpu_implementation(
    void* output,
    void* X,
    int64_t M,
    int64_t N)
{
    const int64_t n = M * N;
    constexpr int THREADS = 256;
    const dim3 grid(static_cast<unsigned>((n + THREADS - 1) / THREADS));
    new_gelu_kernel<<<grid, THREADS>>>(
        static_cast<const float*>(X),
        static_cast<float*>(output),
        n);
}
