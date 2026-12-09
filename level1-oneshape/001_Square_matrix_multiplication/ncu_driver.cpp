#include <torch/torch.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

void launch_gpu_implementation(void* output, void* A, void* B, int64_t N);

int main(int argc, char** argv) {
    int64_t N = 4096;
    if (argc >= 2) {
        N = std::strtoll(argv[1], nullptr, 10);
    }
    if (N <= 0) {
        std::fprintf(stderr, "ncu_driver: invalid N=%lld\n", (long long)N);
        return 2;
    }

    const auto opts =
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    torch::manual_seed(0);
    auto A = torch::randn({N, N}, opts);
    auto B = torch::randn({N, N}, opts);
    auto out = torch::empty({N, N}, opts);

    (void)cudaGetLastError();
    cudaProfilerStart();
    launch_gpu_implementation(out.data_ptr(), A.data_ptr(), B.data_ptr(), N);
    const cudaError_t err = cudaDeviceSynchronize();
    cudaProfilerStop();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "ncu_driver: CUDA error: %s\n", cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
