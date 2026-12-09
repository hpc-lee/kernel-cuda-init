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
    int64_t M,
    int64_t K,
    int64_t N);

int main(int argc, char** argv) {
    int64_t M = 1024;
    int64_t K = 4096;
    int64_t N = 2048;
    if (argc >= 4) {
        M = std::strtoll(argv[1], nullptr, 10);
        K = std::strtoll(argv[2], nullptr, 10);
        N = std::strtoll(argv[3], nullptr, 10);
    }
    if (M <= 0 || K <= 0 || N <= 0) {
        std::fprintf(stderr, "ncu_driver: invalid shape %lld %lld %lld\n",
                     (long long)M, (long long)K, (long long)N);
        return 2;
    }

    const auto opts =
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    torch::manual_seed(0);
    auto A = torch::randn({M, K}, opts);
    auto B = torch::randn({K, N}, opts);
    auto out = torch::empty({M, N}, opts);

    (void)cudaGetLastError();
    cudaProfilerStart();
    launch_gpu_implementation(out.data_ptr(), A.data_ptr(), B.data_ptr(), M, K, N);
    const cudaError_t err = cudaDeviceSynchronize();
    cudaProfilerStop();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "ncu_driver: CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
