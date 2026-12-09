// NCU profiling entry template. Copy to
// level1-oneshape/<id>_<name>/ncu_driver.cpp and replace the TODO markers.
// It launches the kernel once with fixed inputs; no correctness check.
#include <torch/torch.h>
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

// TODO(new operator): keep the signature identical to driver.cpp.
void launch_gpu_implementation(
    void* output,
    void* X,
    int64_t M,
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
    // TODO(new operator): replace the default shape and argument count.
    int64_t sM = 2048;
    if (argc > 1) sM = std::strtoll(argv[1], nullptr, 10);
    int64_t sN = 65536;
    if (argc > 2) sN = std::strtoll(argv[2], nullptr, 10);
    if (sM <= 0 || sN <= 0) {
        std::fprintf(stderr, "ncu_driver: invalid shape\n");
        return 2;
    }

    const auto opts =
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    torch::manual_seed(0);
    auto X = input({sM, sN}, 0.0f);
    auto out = torch::empty({sM, sN}, opts);
    (void)cudaGetLastError();
    cudaProfilerStart();
    launch_gpu_implementation(
        out.data_ptr(), X.data_ptr(), sM, sN);
    const cudaError_t err = cudaDeviceSynchronize();
    cudaProfilerStop();
    if (err != cudaSuccess) {
        std::fprintf(stderr, "ncu_driver: CUDA error: %s\n",
                     cudaGetErrorString(err));
        return 1;
    }
    return 0;
}
