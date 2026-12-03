#include <cstdint>
#include <cuda_runtime.h>

__global__ void matmul_naive(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int64_t M,
    int64_t K,
    int64_t N)
{
    const int64_t col = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t row = static_cast<int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) {
        return;
    }

    float acc = 0.0f;
    for (int64_t k = 0; k < K; ++k) {
        acc += A[row * K + k] * B[k * N + col];
    }
    C[row * N + col] = acc;
}

void launch_gpu_implementation(
    void* output,
    void* A,
    void* B,
    int64_t M,
    int64_t K,
    int64_t N)
{
    constexpr int TILE = 16;
    const dim3 block(TILE, TILE);
    const dim3 grid(
        static_cast<unsigned>((N + TILE - 1) / TILE),
        static_cast<unsigned>((M + TILE - 1) / TILE));
    matmul_naive<<<grid, block>>>(
        static_cast<const float*>(A),
        static_cast<const float*>(B),
        static_cast<float*>(output),
        M, K, N);
}
