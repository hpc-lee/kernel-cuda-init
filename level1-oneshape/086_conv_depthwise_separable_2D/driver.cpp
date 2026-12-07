#include <torch/torch.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

void launch_gpu_implementation(
    void* output,
    void* X,
    void* WtDepth,
    void* WtPoint,
    int64_t B,
    int64_t Cin,
    int64_t H,
    int64_t W,
    int64_t Cout);

namespace {

void kb_poison(torch::Tensor& t) {
    if (t.scalar_type() == torch::kFloat16 || t.scalar_type() == torch::kFloat32 ||
        t.scalar_type() == torch::kFloat64) {
        t.fill_(std::numeric_limits<double>::quiet_NaN());
    } else {
        t.fill_(std::numeric_limits<int64_t>::min());
    }
}

bool kb_all_finite(const torch::Tensor& t) {
    auto flat = t.flatten();
    const int64_t n = flat.numel();
    const int64_t chunk = 1 << 22;
    for (int64_t start = 0; start < n; start += chunk) {
        const int64_t len = (n - start < chunk) ? (n - start) : chunk;
        if (!torch::isfinite(flat.narrow(0, start, len)).all().item<bool>()) {
            return false;
        }
    }
    return true;
}

bool kb_close(const torch::Tensor& out, const torch::Tensor& ref, float tol) {
    if (!kb_all_finite(out)) {
        return false;
    }
    if (!kb_all_finite(ref)) {
        return torch::allclose(out, ref, tol, tol);
    }
    auto ref_flat = ref.flatten();
    const int64_t n = ref_flat.numel();
    const int64_t chunk = 1 << 22;
    double scale = 0.0;
    for (int64_t start = 0; start < n; start += chunk) {
        const int64_t len = (n - start < chunk) ? (n - start) : chunk;
        scale = std::max(
            scale, ref_flat.narrow(0, start, len).abs().max().item<double>());
    }
    if (scale == 0.0) {
        return torch::allclose(out, ref, tol, tol);
    }
    auto out_flat = out.flatten();
    for (int64_t start = 0; start < n; start += chunk) {
        const int64_t len = (n - start < chunk) ? (n - start) : chunk;
        auto o = out_flat.narrow(0, start, len) / scale;
        auto r = ref_flat.narrow(0, start, len) / scale;
        if (!torch::allclose(o, r, tol, tol)) {
            return false;
        }
    }
    return true;
}

constexpr float kTol = 1e-2f;
constexpr int kWarmup = 5;
constexpr int kTrials = 10;
constexpr float kWeightScale = 0.3333333333f;
constexpr float kPointScale = 0.125f;
const float kOffsets[] = {0.0f, 10.0f};


constexpr int64_t kB = 16;
constexpr int64_t kCin = 64;
constexpr int64_t kH = 512;
constexpr int64_t kW = 512;
constexpr int64_t kCout = 128;

const auto kOpts =
    torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);

static float g_kb_scale = 1.0f;

#define kb_randn(...) ([&]() { \
    auto _kb_t = torch::randn(__VA_ARGS__); \
    if (g_kb_scale != 1.0f) { _kb_t.mul_(g_kb_scale); } \
    return _kb_t; }())
#define kb_rand(...) ([&]() { \
    auto _kb_t = torch::rand(__VA_ARGS__); \
    if (g_kb_scale != 1.0f) { _kb_t.mul_(g_kb_scale); } \
    return _kb_t; }())


torch::Tensor input(std::initializer_list<int64_t> dims, float offset) {
    auto t = kb_randn(dims, kOpts);
    if (offset != 0.0f) {
        t.add_(offset);
    }
    return t;
}

bool verify(float offset) {
    auto X = input({kB, kCin, kH, kW}, offset);
    auto Wd = kb_randn({kCin, 1, 3, 3}, kOpts) * kWeightScale;
    auto Wp = kb_randn({kCout, kCin, 1, 1}, kOpts) * kPointScale;
    auto h = torch::conv2d(X, Wd, torch::Tensor(), at::IntArrayRef({1, 1}), at::IntArrayRef({1, 1}), at::IntArrayRef({1, 1}), kCin);
    auto ref = torch::conv2d(h, Wp, torch::Tensor(), at::IntArrayRef({1, 1}), at::IntArrayRef({0, 0}), at::IntArrayRef({1, 1}), 1);
    auto out = torch::empty_like(ref);
    kb_poison(out);
    launch_gpu_implementation(
        out.data_ptr(), X.data_ptr(), Wd.data_ptr(),
        Wp.data_ptr(), kB, kCin, kH, kW, kCout);
    cudaDeviceSynchronize();

    if (kb_close(out, ref, kTol)) {
        return true;
    }
    std::printf("FAIL B=%lld,Cin=%lld,H=%lld,W=%lld,Cout=%lld offset=%g maxdiff=%g\n",
                (long long)kB, (long long)kCin, (long long)kH, (long long)kW, (long long)kCout, offset,
                (out - ref).abs().max().item<float>());
    return false;
}

double bench() {
    auto X = input({kB, kCin, kH, kW}, 0.0f);
    auto Wd = kb_randn({kCin, 1, 3, 3}, kOpts) * kWeightScale;
    auto Wp = kb_randn({kCout, kCin, 1, 1}, kOpts) * kPointScale;
    auto h = torch::conv2d(X, Wd, torch::Tensor(), at::IntArrayRef({1, 1}), at::IntArrayRef({1, 1}), at::IntArrayRef({1, 1}), kCin);
    auto ref = torch::conv2d(h, Wp, torch::Tensor(), at::IntArrayRef({1, 1}), at::IntArrayRef({0, 0}), at::IntArrayRef({1, 1}), 1);
    auto out = torch::zeros_like(ref);

    for (int i = 0; i < kWarmup; ++i) {
    launch_gpu_implementation(
        out.data_ptr(), X.data_ptr(), Wd.data_ptr(),
        Wp.data_ptr(), kB, kCin, kH, kW, kCout);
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
        out.data_ptr(), X.data_ptr(), Wd.data_ptr(),
        Wp.data_ptr(), kB, kCin, kH, kW, kCout);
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
    std::snprintf(key, sizeof(key), "B=%lld,Cin=%lld,H=%lld,W=%lld,Cout=%lld", (long long)kB, (long long)kCin, (long long)kH, (long long)kW, (long long)kCout);
    std::snprintf(params, sizeof(params), "{\"B\":%lld,\"Cin\":%lld,\"H\":%lld,\"W\":%lld,\"Cout\":%lld}", (long long)kB, (long long)kCin, (long long)kH, (long long)kW, (long long)kCout);
    const long long bytes = (kB * kCin * kH * kW + kCin * 3 * 3 + kCout * kCin + kB * kCout * ((kH + 2 * 1 - 3) + 1) * ((kW + 2 * 1 - 3) + 1)) * 4LL;
    std::printf(
        "BENCH_LINE {\"key\":\"%s\",\"e2e_ms\":%.6f,\"params\":%s,"
        "\"bytes\":%lld,\"ncu_argv\":[\"%lld\",\"%lld\",\"%lld\",\"%lld\",\"%lld\"]}\n",
        key, ms, params, bytes, (long long)kB, (long long)kCin, (long long)kH, (long long)kW, (long long)kCout);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    torch::manual_seed(42);
    at::globalContext().setAllowTF32CuDNN(false);

    const int standard_total =
        static_cast<int>(sizeof(kOffsets) / sizeof(kOffsets[0]));
    int passed = 0;
    for (float offset : kOffsets) {
        passed += verify(offset);
    }

    const float kb_scales[] = {1e5f, 1e-9f};
    const int scaled_total =
        static_cast<int>(sizeof(kb_scales) / sizeof(kb_scales[0]));
    for (float kb_scale : kb_scales) {
        g_kb_scale = kb_scale;
        const bool kb_ok = verify(0.0f);
        std::printf("KB_SCALED scale=%g result=%s\n", kb_scale,
                    kb_ok ? "PASS" : "FAIL");
        passed += kb_ok ? 1 : 0;
    }
    g_kb_scale = 1.0f;

    const int total = standard_total + scaled_total;
    if (passed != total) {
        std::printf("failed: %d/%d checks\n", passed, total);
        return 1;
    }
    std::printf("passed: %d/%d checks\n", passed, total);

    print_bench_line(bench());
    return 0;
}
