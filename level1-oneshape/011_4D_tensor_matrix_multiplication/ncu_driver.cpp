#include <torch/torch.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

void launch_gpu_implementation(
    void* output,
    void* A,
    void* B,
    int64_t B_batch,
    int64_t I,
    int64_t J,
    int64_t L,
    int64_t K);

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
    int64_t sB = 8;
    if (argc > 1) sB = std::strtoll(argv[1], nullptr, 10);
    int64_t sI = 256;
    if (argc > 2) sI = std::strtoll(argv[2], nullptr, 10);
    int64_t sJ = 512;
    if (argc > 3) sJ = std::strtoll(argv[3], nullptr, 10);
    int64_t sL = 256;
    if (argc > 4) sL = std::strtoll(argv[4], nullptr, 10);
    int64_t sK = 768;
    if (argc > 5) sK = std::strtoll(argv[5], nullptr, 10);
    if (sB <= 0 || sI <= 0 || sJ <= 0 || sL <= 0 || sK <= 0) {
        std::fprintf(stderr, "ncu_driver: invalid shape\n");
        return 2;
    }

    const auto opts =
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    torch::manual_seed(0);
    auto A = input({sB, sI, sJ, sL}, 0.0f);
    auto B = input({sL, sK}, 0.0f);
    auto out = torch::empty({sB, sI, sJ, sK}, opts);
    (void)cudaGetLastError();
    cudaProfilerStart();
    launch_gpu_implementation(
        out.data_ptr(), A.data_ptr(), B.data_ptr(), sB, sI, sJ, sL, sK);
    const cudaError_t err = cudaDeviceSynchronize();
    cudaProfilerStop();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "ncu_driver: CUDA error: %s\n",
                     cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
