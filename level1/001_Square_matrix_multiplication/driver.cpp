#include <torch/torch.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

void launch_gpu_implementation(void* output, void* A, void* B, int64_t N);

namespace {

constexpr float kTol = 1e-2f;
constexpr int kWarmup = 5;
constexpr int kTrials = 10;
constexpr float kOffsets[] = {0.0f, 10.0f};

const int64_t kShapes[] = {128, 256, 512, 1000, 1024, 2048, 4096};

torch::Tensor input(int64_t rows, int64_t cols, float offset) {
    auto t = torch::randn(
        {rows, cols},
        torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    if (offset != 0.0f) {
        t.add_(offset);
    }
    return t;
}

bool verify(int64_t n, float offset) {
    auto A = input(n, n, offset);
    auto B = input(n, n, offset);
    auto ref = torch::matmul(A, B);
    auto out = torch::zeros_like(ref);

    launch_gpu_implementation(out.data_ptr(), A.data_ptr(), B.data_ptr(), n);
    cudaDeviceSynchronize();

    if (torch::allclose(out, ref, kTol, kTol)) {
        return true;
    }
    std::printf("FAIL N=%lld offset=%g maxdiff=%g\n", (long long)n, offset,
                (out - ref).abs().max().item<float>());
    return false;
}

double bench(int64_t n) {
    auto A = input(n, n, 0.0f);
    auto B = input(n, n, 0.0f);
    auto out = torch::zeros({n, n}, A.options());

    for (int i = 0; i < kWarmup; ++i) {
        launch_gpu_implementation(out.data_ptr(), A.data_ptr(), B.data_ptr(), n);
    }
    cudaDeviceSynchronize();

    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    std::vector<double> times;
    for (int i = 0; i < kTrials; ++i) {
        cudaEventRecord(start);
        launch_gpu_implementation(out.data_ptr(), A.data_ptr(), B.data_ptr(), n);
        cudaEventRecord(stop);
        cudaEventSynchronize(stop);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, start, stop);
        times.push_back(ms);
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    std::sort(times.begin(), times.end());
    const size_t mid = times.size() / 2;
    return times.size() % 2 == 0 ? 0.5 * (times[mid - 1] + times[mid])
                                 : times[mid];
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    torch::manual_seed(42);

    const int n_shapes = static_cast<int>(sizeof(kShapes) / sizeof(kShapes[0]));
    const int n_offsets =
        static_cast<int>(sizeof(kOffsets) / sizeof(kOffsets[0]));
    const int total = n_shapes * n_offsets;

    int passed = 0;
    for (int64_t n : kShapes) {
        for (float offset : kOffsets) {
            passed += verify(n, offset);
        }
    }
    if (passed != total) {
        std::printf("failed: %d/%d checks\n", passed, total);
        return 1;
    }
    std::printf("passed: %d/%d checks\n", passed, total);

    for (int64_t n : kShapes) {
        const long long bytes = 3LL * n * n * 4LL;
        std::printf(
            "BENCH_LINE {\"key\":\"N=%lld\",\"e2e_ms\":%.6f,\"params\":{\"N\":%lld},"
            "\"bytes\":%lld,\"ncu_argv\":[\"%lld\"]}\n",
            (long long)n, bench(n), (long long)n, bytes, (long long)n);
    }
    return 0;
}
