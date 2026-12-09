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
    int64_t batch,
    int64_t M,
    int64_t K,
    int64_t N);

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
    int64_t sN = 16;
    if (argc > 1) sN = std::strtoll(argv[1], nullptr, 10);
    int64_t sM = 1024;
    if (argc > 2) sM = std::strtoll(argv[2], nullptr, 10);
    int64_t sK = 2048;
    if (argc > 3) sK = std::strtoll(argv[3], nullptr, 10);
    int64_t sL = 768;
    if (argc > 4) sL = std::strtoll(argv[4], nullptr, 10);
    if (sN <= 0 || sM <= 0 || sK <= 0 || sL <= 0) {
        std::fprintf(stderr, "ncu_driver: invalid shape\n");
        return 2;
    }

    const auto opts =
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    torch::manual_seed(0);
    auto A = input({sN, sM, sK}, 0.0f);
    auto B = input({sK, sL}, 0.0f);
    auto out = torch::empty({sN, sM, sL}, opts);
    (void)cudaGetLastError();
    cudaProfilerStart();
    launch_gpu_implementation(
        out.data_ptr(), A.data_ptr(), B.data_ptr(), sN, sM, sK, sL);
    const cudaError_t err = cudaDeviceSynchronize();
    cudaProfilerStop();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "ncu_driver: CUDA error: %s\n",
                     cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
