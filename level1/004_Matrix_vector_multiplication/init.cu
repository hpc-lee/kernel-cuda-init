#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int THREADS = 256;

__global__ void matvec_kernel(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int64_t M,
    int64_t K)
{
    __shared__ float partial[THREADS];

    const int64_t row = blockIdx.x;
    float acc = 0.0f;
    for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
        acc += A[row * K + k] * B[k];
    }

    partial[threadIdx.x] = acc;
    __syncthreads();
    for (int stride = THREADS / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            partial[threadIdx.x] += partial[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        C[row] = partial[0];
    }
}

}  // namespace

void launch_gpu_implementation(
    void* output,
    void* A,
    void* B,
    int64_t M,
    int64_t K)
{
    matvec_kernel<<<static_cast<unsigned>(M), THREADS>>>(
        static_cast<const float*>(A),
        static_cast<const float*>(B),
        static_cast<float*>(output),
        M, K);
}
