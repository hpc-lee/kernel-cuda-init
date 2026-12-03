#include <torch/torch.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

void launch_gpu_implementation(
    void* output,
    void* P,
    void* T,
    int64_t n);

namespace {

constexpr float kTol = 1e-2f;
constexpr int kWarmup = 5;
constexpr int kTrials = 10;

const float kOffsets[] = {0.0f, 10.0f};
constexpr int64_t kShape = 2048;

constexpr int64_t kRows = kShape;
constexpr int64_t kCols = 32768;

const auto kOpts =
    torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);

torch::Tensor input(std::initializer_list<int64_t> dims, float offset) {
    auto t = torch::randn(dims, kOpts);
    if (offset != 0.0f) {
        t.add_(offset);
    }
    return t;
}

bool verify(float offset) {
    auto P = input({kRows, kCols}, offset);
    auto T = input({kRows, kCols}, offset);
    auto ref = torch::where((P - T).abs() < 1.0f,
                                      0.5f * (P - T) * (P - T),
                                      (P - T).abs() - 0.5f).mean();
    auto out = torch::zeros_like(ref);
    launch_gpu_implementation(
        out.data_ptr(), P.data_ptr(), T.data_ptr(), kRows * kCols);
    cudaDeviceSynchronize();

    if (torch::allclose(out, ref, kTol, kTol)) {
        return true;
    }
    std::printf("FAIL Rows=%lld,Cols=%lld offset=%g maxdiff=%g\n",
                (long long)kRows, (long long)kCols, offset,
                (out - ref).abs().max().item<float>());
    return false;
}

double bench() {
    auto P = input({kRows, kCols}, 0.0f);
    auto T = input({kRows, kCols}, 0.0f);
    auto ref = torch::where((P - T).abs() < 1.0f,
                                      0.5f * (P - T) * (P - T),
                                      (P - T).abs() - 0.5f).mean();
    auto out = torch::zeros_like(ref);

    for (int i = 0; i < kWarmup; ++i) {
    launch_gpu_implementation(
        out.data_ptr(), P.data_ptr(), T.data_ptr(), kRows * kCols);
    }
    cudaDeviceSynchronize();

    cudaEvent_t start;
    cudaEvent_t stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    std::vector<double> times;
    for (int i = 0; i < kTrials; ++i) {
        cudaEventRecord(start);
    launch_gpu_implementation(
        out.data_ptr(), P.data_ptr(), T.data_ptr(), kRows * kCols);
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

void print_bench_line(double ms) {
    char key[256];
    char params[512];
    std::snprintf(key, sizeof(key), "Rows=%lld,Cols=%lld", (long long)kRows, (long long)kCols);
    std::snprintf(params, sizeof(params), "{\"Rows\":%lld,\"Cols\":%lld}", (long long)kRows, (long long)kCols);
    const long long bytes = (2LL * kRows * kCols * 4LL + 4LL);
    std::printf(
        "BENCH_LINE {\"key\":\"%s\",\"e2e_ms\":%.6f,\"params\":%s,"
        "\"bytes\":%lld,\"ncu_argv\":[\"%lld\",\"%lld\"]}\n",
        key, ms, params, bytes, (long long)kRows, (long long)kCols);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    torch::manual_seed(42);
    at::globalContext().setAllowTF32CuDNN(false);

    const int total = static_cast<int>(sizeof(kOffsets) / sizeof(kOffsets[0]));
    int passed = 0;
    for (float offset : kOffsets) {
        passed += verify(offset);
    }
    if (passed != total) {
        std::printf("failed: %d/%d checks\n", passed, total);
        return 1;
    }
    std::printf("passed: %d/%d checks\n", passed, total);

    print_bench_line(bench());
    return 0;
}
