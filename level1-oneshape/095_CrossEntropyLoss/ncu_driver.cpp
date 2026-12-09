#include <torch/torch.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

void launch_gpu_implementation(
    void* output,
    void* X,
    void* T,
    int64_t rows,
    int64_t cols);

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

torch::Tensor target(int64_t rows, int64_t classes) {
    return torch::randint(0, classes, {rows}, kOpts.dtype(torch::kLong));
}

}  // namespace

int main(int argc, char** argv) {
    int64_t sRows = 32768;
    if (argc > 1) sRows = std::strtoll(argv[1], nullptr, 10);
    int64_t sClasses = 4096;
    if (argc > 2) sClasses = std::strtoll(argv[2], nullptr, 10);
    if (sRows <= 0 || sClasses <= 0) {
        std::fprintf(stderr, "ncu_driver: invalid shape\n");
        return 2;
    }

    const auto opts =
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    torch::manual_seed(0);
    auto X = input({sRows, sClasses}, 0.0f);
    auto T = target(sRows, sClasses);
    auto out = torch::empty(at::IntArrayRef({}), opts);
    (void)cudaGetLastError();
    cudaProfilerStart();
    launch_gpu_implementation(
        out.data_ptr(), X.data_ptr(), T.data_ptr(), sRows, sClasses);
    const cudaError_t err = cudaDeviceSynchronize();
    cudaProfilerStop();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "ncu_driver: CUDA error: %s\n",
                     cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
