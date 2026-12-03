#include <cstdint>
#include <cuda_runtime.h>

namespace {

__global__ void diag_matmul_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int64_t N,
    int64_t M)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= N * M) {
        return;
    }
    const int64_t i = idx / M;
    C[idx] = A[i] * B[idx];
}

}  // namespace

void launch_gpu_implementation(
    void* output,
    void* A,
    void* B,
    int64_t N,
    int64_t M)
{
    const int64_t n = N * M;
    constexpr int THREADS = 256;
    const dim3 grid(static_cast<unsigned>((n + THREADS - 1) / THREADS));
    diag_matmul_kernel<<<grid, THREADS>>>(
        static_cast<const float*>(A),
        static_cast<const float*>(B),
        static_cast<float*>(output),
        N, M);
}
