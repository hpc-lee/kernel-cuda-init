#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int TILE = 16;

__global__ void matmul_lower_triangular_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int64_t N)
{
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    const int64_t row0 = static_cast<int64_t>(blockIdx.y) * TILE;
    const int64_t col0 = static_cast<int64_t>(blockIdx.x) * TILE;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    float acc = 0.0f;
    for (int64_t k0 = 0; k0 < N; k0 += TILE) {
        const int64_t ar = row0 + ty;
        const int64_t ac = k0 + tx;
        As[ty][tx] = (ar < N && ac < N) ? A[ar * N + ac] : 0.0f;
        const int64_t br = k0 + ty;
        const int64_t bc = col0 + tx;
        Bs[ty][tx] = (br < N && bc < N) ? B[br * N + bc] : 0.0f;
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < TILE; ++kk) {
            acc += As[ty][kk] * Bs[kk][tx];
        }
        __syncthreads();
    }

    const int64_t row = row0 + ty;
    const int64_t col = col0 + tx;
    if (row < N && col < N) {
        C[row * N + col] = (row >= col) ? acc : 0.0f;
    }
}

}  // namespace

void launch_gpu_implementation(
    void* output,
    void* A,
    void* B,
    int64_t N)
{
    const dim3 block(TILE, TILE);
    const dim3 grid(
        static_cast<unsigned>((N + TILE - 1) / TILE),
        static_cast<unsigned>((N + TILE - 1) / TILE));
    matmul_lower_triangular_kernel<<<grid, block>>>(
        static_cast<const float*>(A),
        static_cast<const float*>(B),
        static_cast<float*>(output),
        N);
}
