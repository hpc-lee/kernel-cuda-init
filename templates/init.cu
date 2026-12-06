// Kernel template. Copy to level1-oneshape/<id>_<name>/init.cu and replace
// the example body. Keep the export name and signature in sync with driver.cpp.
//
// Contract:
//   * write every element of output; never rely on pre-zeroed memory;
//   * use every input element; no subsampling or stride tricks;
//   * stay within the timed launch (no deferred work);
//   * fp32 correctness over the full finite range.
#include <cstdint>
#include <cuda_runtime.h>

namespace {

// TODO(new operator): replace with the operator's kernel(s).
__global__ void kernel_template(
    const float* __restrict__ X,
    float* __restrict__ Y,
    int64_t n)
{
    const int64_t idx =
        static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float v = X[idx];
        Y[idx] = v > 0.0f ? v : 0.0f;
    }
}

}  // namespace

// TODO(new operator): keep the parameter list identical to driver.cpp.
void launch_gpu_implementation(
    void* output,
    void* X,
    int64_t M,
    int64_t N)
{
    const int64_t n = M * N;
    constexpr int THREADS = 256;
    const dim3 grid(static_cast<unsigned>((n + THREADS - 1) / THREADS));
    kernel_template<<<grid, THREADS>>>(
        static_cast<const float*>(X),
        static_cast<float*>(output),
        n);
}
