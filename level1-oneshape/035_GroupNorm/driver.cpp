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
    int64_t B,
    int64_t C,
    int64_t H,
    int64_t W,
    int64_t groups,
    float eps);

namespace {

static int g_kb_spike_trial = 0;
static int64_t g_kb_spike_seq = 0;

void kb_apply_spike(torch::Tensor& t, int trial, int64_t seq) {
    if (t.scalar_type() != torch::kFloat32) {
        return;
    }
    auto flat = t.flatten();
    const int64_t n = flat.numel();
    if (n == 0) {
        return;
    }
    const int64_t phase = (trial * 5) % 16;
    auto idx = torch::arange(
        phase, n, 16, flat.options().dtype(torch::kInt64));
    if (idx.numel() > 0) {
        flat.index_fill_(0, idx, 100.0f);
    }
    const uint64_t h =
        static_cast<uint64_t>(trial) * 1315423911u +
        static_cast<uint64_t>(seq + 1) * 2654435761u;
    auto one = torch::tensor(
        {static_cast<int64_t>(h % static_cast<uint64_t>(n))},
        flat.options().dtype(torch::kInt64));
    flat.index_fill_(0, one, 1e6f);
}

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
constexpr float kEps = 1e-5f;
constexpr int64_t kGroups = 8;
const float kOffsets[] = {0.0f, 10.0f};
constexpr int64_t kShape = 112;

constexpr int64_t kB = kShape;
constexpr int64_t kC = 64;
constexpr int64_t kH = 512;
constexpr int64_t kW = 512;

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
    if (g_kb_spike_trial > 0) {
        kb_apply_spike(t, g_kb_spike_trial, g_kb_spike_seq++);
    }
    return t;
}

bool verify(float offset) {
    auto X = input({kB, kC, kH, kW}, offset);
    auto xv = X.reshape({kB, kGroups, (kC / kGroups) * kH * kW});
    auto mean = xv.mean({2}, true);
    auto var = xv.var({2}, false, true);
    auto ref = ((xv - mean) / torch::sqrt(var + kEps)).reshape(X.sizes());
    auto out = torch::empty_like(ref);
    kb_poison(out);
    launch_gpu_implementation(
        out.data_ptr(), X.data_ptr(), kB, kC, kH, kW, kGroups, kEps);
    cudaDeviceSynchronize();

    if (kb_close(out, ref, kTol)) {
        return true;
    }
    std::printf("FAIL B=%lld,C=%lld,H=%lld,W=%lld offset=%g maxdiff=%g\n",
                (long long)kB, (long long)kC, (long long)kH, (long long)kW,
                offset, (out - ref).abs().max().item<float>());
    return false;
}

double bench() {
    auto X = input({kB, kC, kH, kW}, 0.0f);
    auto xv = X.reshape({kB, kGroups, (kC / kGroups) * kH * kW});
    auto mean = xv.mean({2}, true);
    auto var = xv.var({2}, false, true);
    auto ref = ((xv - mean) / torch::sqrt(var + kEps)).reshape(X.sizes());
    auto out = torch::zeros_like(ref);

    for (int i = 0; i < kWarmup; ++i) {
    launch_gpu_implementation(
        out.data_ptr(), X.data_ptr(), kB, kC, kH, kW, kGroups, kEps);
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
        out.data_ptr(), X.data_ptr(), kB, kC, kH, kW, kGroups, kEps);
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
    std::snprintf(key, sizeof(key), "B=%lld,C=%lld,H=%lld,W=%lld", (long long)kB, (long long)kC, (long long)kH, (long long)kW);
    std::snprintf(params, sizeof(params), "{\"B\":%lld,\"C\":%lld,\"H\":%lld,\"W\":%lld}", (long long)kB, (long long)kC, (long long)kH, (long long)kW);
    const long long bytes = 2LL * kB * kC * kH * kW * 4LL;
    std::printf(
        "BENCH_LINE {\"key\":\"%s\",\"e2e_ms\":%.6f,\"params\":%s,"
        "\"bytes\":%lld,\"ncu_argv\":[\"%lld\",\"%lld\",\"%lld\",\"%lld\"]}\n",
        key, ms, params, bytes, (long long)kB, (long long)kC, (long long)kH, (long long)kW);
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    torch::manual_seed(42);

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

    const int spike_total = 3;
    for (int kb_trial = 1; kb_trial <= spike_total; ++kb_trial) {
        g_kb_spike_trial = kb_trial;
        const bool kb_ok = verify(0.0f);
        std::printf("KB_SPIKE trial=%d result=%s\n", kb_trial,
                    kb_ok ? "PASS" : "FAIL");
        passed += kb_ok ? 1 : 0;
    }
    g_kb_spike_trial = 0;

    const int total = standard_total + scaled_total + spike_total;
    if (passed != total) {
        std::printf("failed: %d/%d checks\n", passed, total);
        return 1;
    }
    std::printf("passed: %d/%d checks\n", passed, total);

    print_bench_line(bench());
    return 0;
}
