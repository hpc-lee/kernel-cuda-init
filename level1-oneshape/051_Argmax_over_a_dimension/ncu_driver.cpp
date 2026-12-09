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
    int64_t D1,
    int64_t D2);

namespace {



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
    int64_t sB = 128;
    if (argc > 1) sB = std::strtoll(argv[1], nullptr, 10);
    int64_t sD1 = 4096;
    if (argc > 2) sD1 = std::strtoll(argv[2], nullptr, 10);
    int64_t sD2 = 4095;
    if (argc > 3) sD2 = std::strtoll(argv[3], nullptr, 10);
    if (sB <= 0 || sD1 <= 0 || sD2 <= 0) {
        std::fprintf(stderr, "ncu_driver: invalid shape\n");
        return 2;
    }

    const auto opts =
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    torch::manual_seed(0);
    auto X = input({sB, sD1, sD2}, 0.0f);
    auto out = torch::empty({sB, sD2}, opts.dtype(torch::kLong));
    (void)cudaGetLastError();
    cudaProfilerStart();
    launch_gpu_implementation(
        out.data_ptr(), X.data_ptr(), sB, sD1, sD2);
    const cudaError_t err = cudaDeviceSynchronize();
    cudaProfilerStop();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "ncu_driver: CUDA error: %s\n",
                     cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
