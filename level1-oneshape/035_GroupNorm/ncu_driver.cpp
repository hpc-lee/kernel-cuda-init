#include <torch/torch.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

void launch_gpu_implementation(
    void* output,
    void* X,
    int64_t B,
    int64_t C,
    int64_t H,
    int64_t W,
    int64_t groups,
    float eps);

namespace {

constexpr float kEps = 1e-5f;
constexpr int64_t kGroups = 8;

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
    int64_t sB = 112;
    if (argc > 1) sB = std::strtoll(argv[1], nullptr, 10);
    int64_t sC = 64;
    if (argc > 2) sC = std::strtoll(argv[2], nullptr, 10);
    int64_t sH = 512;
    if (argc > 3) sH = std::strtoll(argv[3], nullptr, 10);
    int64_t sW = 512;
    if (argc > 4) sW = std::strtoll(argv[4], nullptr, 10);
    if (sB <= 0 || sC <= 0 || sH <= 0 || sW <= 0) {
        std::fprintf(stderr, "ncu_driver: invalid shape\n");
        return 2;
    }

    const auto opts =
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    torch::manual_seed(0);
    auto X = input({sB, sC, sH, sW}, 0.0f);
    auto out = torch::empty({sB, sC, sH, sW}, opts);
    (void)cudaGetLastError();
    cudaProfilerStart();
    launch_gpu_implementation(
        out.data_ptr(), X.data_ptr(), sB, sC, sH, sW, kGroups, kEps);
    const cudaError_t err = cudaDeviceSynchronize();
    cudaProfilerStop();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "ncu_driver: CUDA error: %s\n",
                     cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
