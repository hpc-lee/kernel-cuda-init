#include <torch/torch.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

void launch_gpu_implementation(
    void* output,
    void* X,
    void* Mask,
    int64_t rows,
    int64_t cols);

namespace {



const auto kOpts =
    torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);

torch::Tensor input(std::initializer_list<int64_t> dims, float offset) {
    auto t = torch::rand(dims, kOpts);
    if (offset != 0.0f) {
        t.mul_(0.5f);
    }
    return t;
}

}  // namespace

int main(int argc, char** argv) {
    int64_t sRows = 32768;
    if (argc > 1) sRows = std::strtoll(argv[1], nullptr, 10);
    int64_t sCols = 32768;
    if (argc > 2) sCols = std::strtoll(argv[2], nullptr, 10);
    if (sRows <= 0 || sCols <= 0) {
        std::fprintf(stderr, "ncu_driver: invalid shape\n");
        return 2;
    }

    const auto opts =
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    torch::manual_seed(0);
    auto X = input({sRows, sCols}, 0.0f);
    auto mask = torch::rand({sRows, sCols}, kOpts) < 0.5f;
    auto out = torch::empty({sRows, sCols}, opts);
    (void)cudaGetLastError();
    cudaProfilerStart();
    launch_gpu_implementation(
        out.data_ptr(), X.data_ptr(), mask.data_ptr(), sRows, sCols);
    const cudaError_t err = cudaDeviceSynchronize();
    cudaProfilerStop();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "ncu_driver: CUDA error: %s\n",
                     cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
