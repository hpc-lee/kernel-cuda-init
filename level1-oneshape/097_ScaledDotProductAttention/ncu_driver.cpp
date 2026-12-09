#include <torch/torch.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

void launch_gpu_implementation(
    void* output,
    void* Q,
    void* K,
    void* V,
    int64_t B,
    int64_t H,
    int64_t S,
    int64_t E);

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
    int64_t sB = 32;
    if (argc > 1) sB = std::strtoll(argv[1], nullptr, 10);
    int64_t sH = 32;
    if (argc > 2) sH = std::strtoll(argv[2], nullptr, 10);
    int64_t sS = 512;
    if (argc > 3) sS = std::strtoll(argv[3], nullptr, 10);
    int64_t sE = 1024;
    if (argc > 4) sE = std::strtoll(argv[4], nullptr, 10);
    if (sB <= 0 || sH <= 0 || sS <= 0 || sE <= 0) {
        std::fprintf(stderr, "ncu_driver: invalid shape\n");
        return 2;
    }

    const auto opts =
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    torch::manual_seed(0);
    auto Q = input({sB, sH, sS, sE}, 0.0f);
    auto K = input({sB, sH, sS, sE}, 0.0f);
    auto V = input({sB, sH, sS, sE}, 0.0f);
    auto out = torch::empty({sB, sH, sS, sE}, opts);
    (void)cudaGetLastError();
    cudaProfilerStart();
    launch_gpu_implementation(
        out.data_ptr(), Q.data_ptr(), K.data_ptr(), V.data_ptr(),
        sB, sH, sS, sE);
    const cudaError_t err = cudaDeviceSynchronize();
    cudaProfilerStop();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "ncu_driver: CUDA error: %s\n",
                     cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
