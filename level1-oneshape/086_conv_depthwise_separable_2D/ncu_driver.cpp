#include <torch/torch.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

void launch_gpu_implementation(
    void* output,
    void* X,
    void* WtDepth,
    void* WtPoint,
    int64_t B,
    int64_t Cin,
    int64_t H,
    int64_t W,
    int64_t Cout);

namespace {

constexpr float kWeightScale = 0.3333333333f;
constexpr float kPointScale = 0.125f;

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
    int64_t sB = 16;
    if (argc > 1) sB = std::strtoll(argv[1], nullptr, 10);
    int64_t sCin = 64;
    if (argc > 2) sCin = std::strtoll(argv[2], nullptr, 10);
    int64_t sH = 512;
    if (argc > 3) sH = std::strtoll(argv[3], nullptr, 10);
    int64_t sW = 512;
    if (argc > 4) sW = std::strtoll(argv[4], nullptr, 10);
    int64_t sCout = 128;
    if (argc > 5) sCout = std::strtoll(argv[5], nullptr, 10);
    if (sB <= 0 || sCin <= 0 || sH <= 0 || sW <= 0 || sCout <= 0) {
        std::fprintf(stderr, "ncu_driver: invalid shape\n");
        return 2;
    }

    const auto opts =
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    torch::manual_seed(0);
    auto X = input({sB, sCin, sH, sW}, 0.0f);
    auto Wd = torch::randn({sCin, 1, 3, 3}, kOpts) * kWeightScale;
    auto Wp = torch::randn({sCout, sCin, 1, 1}, kOpts) * kPointScale;
    auto out = torch::empty({sB, sCout, (sH + 2 * 1 - 3) + 1, (sW + 2 * 1 - 3) + 1}, opts);
    (void)cudaGetLastError();
    cudaProfilerStart();
    launch_gpu_implementation(
        out.data_ptr(), X.data_ptr(), Wd.data_ptr(),
        Wp.data_ptr(), sB, sCin, sH, sW, sCout);
    const cudaError_t err = cudaDeviceSynchronize();
    cudaProfilerStop();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "ncu_driver: CUDA error: %s\n",
                     cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
