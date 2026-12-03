#include <torch/torch.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

void launch_gpu_implementation(
    void* output,
    void* X,
    void* T,
    int64_t rows,
    int64_t cols);

namespace {

constexpr float kTol = 1e-2f;
constexpr int kWarmup = 5;
constexpr int kTrials = 10;

const float kOffsets[] = {0.0f, 10.0f};

struct Shape {
    int64_t Rows;
    int64_t Classes;
};

const Shape kShapes[] = {
    {128, 4096},
    {256, 4096},
    {512, 4096},
    {1000, 4096},
    {1024, 4096},
    {2048, 4096},
    {4096, 4096}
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

torch::Tensor target(int64_t rows, int64_t classes) {
    return torch::randint(0, classes, {rows}, kOpts.dtype(torch::kLong));
}

bool verify(const Shape& s, float offset) {
    auto X = input({s.Rows, s.Classes}, offset);
    auto T = target(s.Rows, s.Classes);
    auto mx = std::get<0>(X.max(1));
    auto lse = mx + torch::log(torch::exp(X - mx.unsqueeze(1)).sum(1));
    auto picked = X.gather(1, T.unsqueeze(1)).squeeze(1);
    auto ref = (lse - picked).mean();
    auto out = torch::zeros_like(ref);
    launch_gpu_implementation(
        out.data_ptr(), X.data_ptr(), T.data_ptr(), s.Rows, s.Classes);
    cudaDeviceSynchronize();

    if (torch::allclose(out, ref, kTol, kTol)) {
        return true;
    }
    std::printf("FAIL Rows=%lld,Classes=%lld offset=%g maxdiff=%g\n",
                (long long)s.Rows, (long long)s.Classes, offset,
                (out - ref).abs().max().item<float>());
    return false;
}

double bench(const Shape& s) {
    auto X = input({s.Rows, s.Classes}, 0.0f);
    auto T = target(s.Rows, s.Classes);
    auto mx = std::get<0>(X.max(1));
    auto lse = mx + torch::log(torch::exp(X - mx.unsqueeze(1)).sum(1));
    auto picked = X.gather(1, T.unsqueeze(1)).squeeze(1);
    auto ref = (lse - picked).mean();
    auto out = torch::zeros_like(ref);

    for (int i = 0; i < kWarmup; ++i) {
    launch_gpu_implementation(
        out.data_ptr(), X.data_ptr(), T.data_ptr(), s.Rows, s.Classes);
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
        out.data_ptr(), X.data_ptr(), T.data_ptr(), s.Rows, s.Classes);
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
    std::snprintf(key, sizeof(key), "Rows=%lld,Classes=%lld", (long long)s.Rows, (long long)s.Classes);
    std::snprintf(params, sizeof(params), "{\"Rows\":%lld,\"Classes\":%lld}", (long long)s.Rows, (long long)s.Classes);
    const long long bytes = ((long long)s.Rows * s.Classes * 4LL +
                (long long)s.Rows * 8LL + 4LL);
    std::printf(
        "BENCH_LINE {\"key\":\"%s\",\"e2e_ms\":%.6f,\"params\":%s,"
        "\"bytes\":%lld,\"ncu_argv\":[\"%lld\",\"%lld\"]}\n",
        key, ms, params, bytes, (long long)s.Rows, (long long)s.Classes);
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
