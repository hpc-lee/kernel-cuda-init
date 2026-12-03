#include <cstdint>
#include <cuda_runtime.h>

namespace {

constexpr int THREADS = 128;

__global__ void cumsum_reverse_kernel(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int64_t rows,
    int64_t cols)
{
    const int64_t row =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= rows) {
        return;
    }
    const float* x = X + row * cols;
    float* y = Y + row * cols;
    float acc = 0.0f;
    for (int64_t i = cols - 1; i >= 0; --i) {
        acc += x[i];
        y[i] = acc;
    }
}

}  // namespace

void launch_gpu_implementation(
    void* output,
    void* X,
    int64_t rows,
    int64_t cols)
{
    const dim3 grid(static_cast<unsigned>((rows + THREADS - 1) / THREADS));
    cumsum_reverse_kernel<<<grid, THREADS>>>(
        static_cast<const float*>(X),
        static_cast<float*>(output),
        rows, cols);
}
