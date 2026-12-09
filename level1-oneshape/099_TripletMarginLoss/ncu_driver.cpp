#include <torch/torch.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

void launch_gpu_implementation(
    void* output,
    void* A,
    void* P,
    void* N,
    int64_t rows,
    int64_t cols,
    float margin,
    float eps);

namespace {

constexpr float kMargin = 1.0f;
constexpr float kEps = 1e-6f;

const auto kOpts =
    torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);

torch::Tensor input(std::initializer_list<int64_t> dims, float offset) {
    auto t = torch::randn(dims, kOpts);
    if (offset != 0.0f) {
        t.add_(offset);
    }
    return t;
}

}  // namespace

int main(int argc, char** argv) {
    int64_t sRows = 32768;
    if (argc > 1) sRows = std::strtoll(argv[1], nullptr, 10);
    int64_t sCols = 8192;
    if (argc > 2) sCols = std::strtoll(argv[2], nullptr, 10);
    if (sRows <= 0 || sCols <= 0) {
        std::fprintf(stderr, "ncu_driver: invalid shape\n");
        return 2;
    }

    const auto opts =
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    torch::manual_seed(0);
    auto A = input({sRows, sCols}, 0.0f);
    auto P = input({sRows, sCols}, 0.0f);
    auto N = input({sRows, sCols}, 0.0f);
    auto out = torch::empty(at::IntArrayRef({}), opts);
    (void)cudaGetLastError();
    cudaProfilerStart();
    launch_gpu_implementation(
        out.data_ptr(), A.data_ptr(), P.data_ptr(), N.data_ptr(),
        sRows, sCols, kMargin, kEps);
    const cudaError_t err = cudaDeviceSynchronize();
    cudaProfilerStop();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "ncu_driver: CUDA error: %s\n",
                     cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
