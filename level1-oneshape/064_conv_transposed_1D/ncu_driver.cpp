#include <torch/torch.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

void launch_gpu_implementation(
    void* output,
    void* X,
    void* Wt,
    int64_t B,
    int64_t Cin,
    int64_t L,
    int64_t Cout);

namespace {

constexpr float kWeightScale = 0.05103103631f;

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
    int64_t sB = 64;
    if (argc > 1) sB = std::strtoll(argv[1], nullptr, 10);
    int64_t sCin = 128;
    if (argc > 2) sCin = std::strtoll(argv[2], nullptr, 10);
    int64_t sL = 65536;
    if (argc > 3) sL = std::strtoll(argv[3], nullptr, 10);
    int64_t sCout = 128;
    if (argc > 4) sCout = std::strtoll(argv[4], nullptr, 10);
    if (sB <= 0 || sCin <= 0 || sL <= 0 || sCout <= 0) {
        std::fprintf(stderr, "ncu_driver: invalid shape\n");
        return 2;
    }

    const auto opts =
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    torch::manual_seed(0);
    auto X = input({sB, sCin, sL}, 0.0f);
    auto Wt = torch::randn({sCin, sCout / 1, 3}, kOpts) * kWeightScale;
    auto out = torch::empty({sB, sCout, ((sL - 1) * 1 - 2 * 0 + 1 * (3 - 1) + 0 + 1)}, opts);
    (void)cudaGetLastError();
    cudaProfilerStart();
    launch_gpu_implementation(
        out.data_ptr(), X.data_ptr(), Wt.data_ptr(), sB, sCin, sL, sCout);
    const cudaError_t err = cudaDeviceSynchronize();
    cudaProfilerStop();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "ncu_driver: CUDA error: %s\n",
                     cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
