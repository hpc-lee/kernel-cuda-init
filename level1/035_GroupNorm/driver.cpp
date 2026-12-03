#include <torch/torch.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

void launch_gpu_implementation(
    void* output,
    void* X,
    int64_t B,
    int64_t C,
    int64_t H,
    int64_t W,
    int64_t groups,
    float eps);

namespace {

constexpr float kTol = 1e-2f;
constexpr int kWarmup = 5;
constexpr int kTrials = 10;
constexpr float kEps = 1e-5f;
constexpr int64_t kGroups = 8;
const float kOffsets[] = {0.0f, 10.0f};

struct Shape {
    int64_t B;
    int64_t C;
    int64_t H;
    int64_t W;
};

const Shape kShapes[] = {
    {128, 64, 32, 32},
    {256, 64, 32, 32},
    {512, 64, 32, 32},
    {1000, 64, 32, 32},
    {1024, 64, 32, 32},
    {2048, 64, 32, 32},
    {4096, 64, 32, 32}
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
    auto X = input({s.B, s.C, s.H, s.W}, offset);
    auto xv = X.reshape({s.B, kGroups, (s.C / kGroups) * s.H * s.W});
    auto mean = xv.mean({2}, true);
    auto var = xv.var({2}, false, true);
    auto ref = ((xv - mean) / torch::sqrt(var + kEps)).reshape(X.sizes());
    auto out = torch::zeros_like(ref);
    launch_gpu_implementation(
        out.data_ptr(), X.data_ptr(), s.B, s.C, s.H, s.W, kGroups, kEps);
    cudaDeviceSynchronize();

    if (torch::allclose(out, ref, kTol, kTol)) {
        return true;
    }
    std::printf("FAIL B=%lld,C=%lld,H=%lld,W=%lld offset=%g maxdiff=%g\n",
                (long long)s.B, (long long)s.C, (long long)s.H, (long long)s.W,
                offset, (out - ref).abs().max().item<float>());
    return false;
}

double bench(const Shape& s) {
    auto X = input({s.B, s.C, s.H, s.W}, 0.0f);
    auto xv = X.reshape({s.B, kGroups, (s.C / kGroups) * s.H * s.W});
    auto mean = xv.mean({2}, true);
    auto var = xv.var({2}, false, true);
    auto ref = ((xv - mean) / torch::sqrt(var + kEps)).reshape(X.sizes());
    auto out = torch::zeros_like(ref);

    for (int i = 0; i < kWarmup; ++i) {
    launch_gpu_implementation(
        out.data_ptr(), X.data_ptr(), s.B, s.C, s.H, s.W, kGroups, kEps);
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
        out.data_ptr(), X.data_ptr(), s.B, s.C, s.H, s.W, kGroups, kEps);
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
    std::snprintf(key, sizeof(key), "B=%lld,C=%lld,H=%lld,W=%lld", (long long)s.B, (long long)s.C, (long long)s.H, (long long)s.W);
    std::snprintf(params, sizeof(params), "{\"B\":%lld,\"C\":%lld,\"H\":%lld,\"W\":%lld}", (long long)s.B, (long long)s.C, (long long)s.H, (long long)s.W);
    const long long bytes = 2LL * s.B * s.C * s.H * s.W * 4LL;
    std::printf(
        "BENCH_LINE {\"key\":\"%s\",\"e2e_ms\":%.6f,\"params\":%s,"
        "\"bytes\":%lld,\"ncu_argv\":[\"%lld\",\"%lld\",\"%lld\",\"%lld\"]}\n",
        key, ms, params, bytes, (long long)s.B, (long long)s.C, (long long)s.H, (long long)s.W);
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
