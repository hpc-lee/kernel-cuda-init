#include <torch/torch.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

void launch_gpu_implementation(
    void* output,
    void* A,
    void* P,
    void* N,
    int64_t rows,
    int64_t cols,
    float margin,
    float eps);

namespace {

constexpr float kTol = 1e-2f;
constexpr int kWarmup = 5;
constexpr int kTrials = 10;
constexpr float kMargin = 1.0f;
constexpr float kEps = 1e-6f;
const float kOffsets[] = {0.0f, 10.0f};

struct Shape {
    int64_t Rows;
    int64_t Cols;
};

const Shape kShapes[] = {
    {128, 32768},
    {256, 32768},
    {512, 32768},
    {1000, 32768},
    {1024, 32768},
    {2048, 32768},
    {4096, 32768}
};

const auto kOpts =
    torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);

torch::Tensor input(std::initializer_list<int64_t> dims, float offset) {
    auto t = torch::randn(dims, kOpts);
    if (offset != 0.0f) {
        t.add_(offset);
    }
    return t;
}

bool verify(const Shape& s, float offset) {
    auto A = input({s.Rows, s.Cols}, offset);
    auto P = input({s.Rows, s.Cols}, offset);
    auto N = input({s.Rows, s.Cols}, offset);
    auto ref = (((A - P + kEps).pow(2)).sum(1).sqrt() -
                                      ((A - N + kEps).pow(2)).sum(1).sqrt() + kMargin)
                                         .clamp_min(0.0f).mean();
    auto out = torch::zeros_like(ref);
    launch_gpu_implementation(
        out.data_ptr(), A.data_ptr(), P.data_ptr(), N.data_ptr(),
        s.Rows, s.Cols, kMargin, kEps);
    cudaDeviceSynchronize();

    if (torch::allclose(out, ref, kTol, kTol)) {
        return true;
    }
    std::printf("FAIL Rows=%lld,Cols=%lld offset=%g maxdiff=%g\n",
                (long long)s.Rows, (long long)s.Cols, offset,
                (out - ref).abs().max().item<float>());
    return false;
}

double bench(const Shape& s) {
    auto A = input({s.Rows, s.Cols}, 0.0f);
    auto P = input({s.Rows, s.Cols}, 0.0f);
    auto N = input({s.Rows, s.Cols}, 0.0f);
    auto ref = (((A - P + kEps).pow(2)).sum(1).sqrt() -
                                      ((A - N + kEps).pow(2)).sum(1).sqrt() + kMargin)
                                         .clamp_min(0.0f).mean();
    auto out = torch::zeros_like(ref);

    for (int i = 0; i < kWarmup; ++i) {
    launch_gpu_implementation(
        out.data_ptr(), A.data_ptr(), P.data_ptr(), N.data_ptr(),
        s.Rows, s.Cols, kMargin, kEps);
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
        out.data_ptr(), A.data_ptr(), P.data_ptr(), N.data_ptr(),
        s.Rows, s.Cols, kMargin, kEps);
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

void print_bench_line(const Shape& s, double ms) {
    char key[256];
    char params[512];
    std::snprintf(key, sizeof(key), "Rows=%lld,Cols=%lld", (long long)s.Rows, (long long)s.Cols);
    std::snprintf(params, sizeof(params), "{\"Rows\":%lld,\"Cols\":%lld}", (long long)s.Rows, (long long)s.Cols);
    const long long bytes = (3LL * s.Rows * s.Cols * 4LL + 4LL);
    std::printf(
        "BENCH_LINE {\"key\":\"%s\",\"e2e_ms\":%.6f,\"params\":%s,"
        "\"bytes\":%lld,\"ncu_argv\":[\"%lld\",\"%lld\"]}\n",
        key, ms, params, bytes, (long long)s.Rows, (long long)s.Cols);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    torch::manual_seed(42);
    at::globalContext().setAllowTF32CuDNN(false);

    const int n_shapes = static_cast<int>(sizeof(kShapes) / sizeof(kShapes[0]));
    const int n_offsets =
        static_cast<int>(sizeof(kOffsets) / sizeof(kOffsets[0]));
    const int total = n_shapes * n_offsets;

    int passed = 0;
    for (const Shape& s : kShapes) {
        for (float offset : kOffsets) {
            passed += verify(s, offset);
        }
    }
    if (passed != total) {
        std::printf("failed: %d/%d checks\n", passed, total);
        return 1;
    }
    std::printf("passed: %d/%d checks\n", passed, total);

    for (const Shape& s : kShapes) {
        print_bench_line(s, bench(s));
    }
    return 0;
}
