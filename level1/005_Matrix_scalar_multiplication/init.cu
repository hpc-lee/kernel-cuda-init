#include <cstdint>
#include <cuda_runtime.h>

namespace {

__global__ void scale_kernel(
    const float* __restrict__ A,
    float* __restrict__ C,
    float s,
    int64_t n)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        C[idx] = A[idx] * s;
    }
}

}  // namespace

void launch_gpu_implementation(
    void* output,
    void* A,
    float s,
    int64_t M,
    int64_t N)
{
    const int64_t n = M * N;
    constexpr int THREADS = 256;
    const dim3 grid(static_cast<unsigned>((n + THREADS - 1) / THREADS));
    scale_kernel<<<grid, THREADS>>>(
        static_cast<const float*>(A),
        static_cast<float*>(output),
        s, n);
}
