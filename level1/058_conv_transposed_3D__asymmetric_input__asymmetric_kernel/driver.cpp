#include <torch/torch.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

void launch_gpu_implementation(
    void* output,
    void* X,
    void* Wt,
    int64_t B,
    int64_t Cin,
    int64_t D,
    int64_t H,
    int64_t W,
    int64_t Cout);

namespace {

constexpr float kTol = 1e-2f;
constexpr int kWarmup = 5;
constexpr int kTrials = 10;
constexpr float kWeightScale = 0.01725163898f;
const float kOffsets[] = {0.0f, 10.0f};

struct Shape {
    int64_t B;
    int64_t Cin;
    int64_t D;
    int64_t H;
    int64_t W;
    int64_t Cout;
};

const Shape kShapes[] = {
    {2, 32, 8, 16, 32, 16},
    {2, 32, 16, 32, 64, 16},
    {4, 32, 16, 32, 64, 16}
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
    auto X = input({s.B, s.Cin, s.D, s.H, s.W}, offset);
    auto Wt = torch::randn({s.Cin, s.Cout / 1, 3, 5, 7}, kOpts) * kWeightScale;
    auto ref = torch::conv_transpose3d(X, Wt, torch::Tensor(), at::IntArrayRef({1, 1, 1}), at::IntArrayRef({0, 0, 0}), at::IntArrayRef({0, 0, 0}), 1, at::IntArrayRef({1, 1, 1}));
    auto out = torch::zeros_like(ref);
    launch_gpu_implementation(
        out.data_ptr(), X.data_ptr(), Wt.data_ptr(), s.B, s.Cin, s.D, s.H, s.W, s.Cout);
    cudaDeviceSynchronize();

    if (torch::allclose(out, ref, kTol, kTol)) {
        return true;
    }
    std::printf("FAIL B=%lld,Cin=%lld,D=%lld,H=%lld,W=%lld,Cout=%lld offset=%g maxdiff=%g\n",
                (long long)s.B, (long long)s.Cin, (long long)s.D, (long long)s.H, (long long)s.W, (long long)s.Cout, offset,
                (out - ref).abs().max().item<float>());
    return false;
}

double bench(const Shape& s) {
    auto X = input({s.B, s.Cin, s.D, s.H, s.W}, 0.0f);
    auto Wt = torch::randn({s.Cin, s.Cout / 1, 3, 5, 7}, kOpts) * kWeightScale;
    auto ref = torch::conv_transpose3d(X, Wt, torch::Tensor(), at::IntArrayRef({1, 1, 1}), at::IntArrayRef({0, 0, 0}), at::IntArrayRef({0, 0, 0}), 1, at::IntArrayRef({1, 1, 1}));
    auto out = torch::zeros_like(ref);

    for (int i = 0; i < kWarmup; ++i) {
    launch_gpu_implementation(
        out.data_ptr(), X.data_ptr(), Wt.data_ptr(), s.B, s.Cin, s.D, s.H, s.W, s.Cout);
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
        out.data_ptr(), X.data_ptr(), Wt.data_ptr(), s.B, s.Cin, s.D, s.H, s.W, s.Cout);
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
    std::snprintf(key, sizeof(key), "B=%lld,Cin=%lld,D=%lld,H=%lld,W=%lld,Cout=%lld", (long long)s.B, (long long)s.Cin, (long long)s.D, (long long)s.H, (long long)s.W, (long long)s.Cout);
    std::snprintf(params, sizeof(params), "{\"B\":%lld,\"Cin\":%lld,\"D\":%lld,\"H\":%lld,\"W\":%lld,\"Cout\":%lld}", (long long)s.B, (long long)s.Cin, (long long)s.D, (long long)s.H, (long long)s.W, (long long)s.Cout);
    const long long bytes = (s.B * s.Cin * s.D * s.H * s.W * s.Cout + s.Cin * (s.Cout / 1) * 3 * 5 * 7 + s.B * s.Cout * (((s.D - 1) * 1 - 2 * 0 + 1 * (3 - 1) + 0 + 1)) * (((s.H - 1) * 1 - 2 * 0 + 1 * (5 - 1) + 0 + 1)) * (((s.W - 1) * 1 - 2 * 0 + 1 * (7 - 1) + 0 + 1))) * 4LL;
    std::printf(
        "BENCH_LINE {\"key\":\"%s\",\"e2e_ms\":%.6f,\"params\":%s,"
        "\"bytes\":%lld,\"ncu_argv\":[\"%lld\",\"%lld\",\"%lld\",\"%lld\",\"%lld\",\"%lld\"]}\n",
        key, ms, params, bytes, (long long)s.B, (long long)s.Cin, (long long)s.D, (long long)s.H, (long long)s.W, (long long)s.Cout);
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
