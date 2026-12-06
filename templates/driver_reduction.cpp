// Template for reduction-like operators: norm / loss / pooling / scan /
// reduction. Copy to level1-oneshape/<id>_<name>/driver.cpp and replace every
// TODO(new operator) marker. Keep kb_poison, kb_close and the KB_SPIKE cases.
#include <torch/torch.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>

// TODO(new operator): declare the operator's launch signature.
void launch_gpu_implementation(
    void* output,
    void* X,
    int64_t B,
    int64_t D1,
    int64_t D2);

namespace {

static int g_kb_spike_trial = 0;
static int64_t g_kb_spike_seq = 0;

// Structured input: a periodic spike defeats fixed-stride subsampling, and
// the extreme spike defeats random subsampling across the three trials.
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
        // TODO(new operator): use a negative spike for Min/Argmin-style ops.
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

bool kb_close(const torch::Tensor& out, const torch::Tensor& ref, float tol) {
    if (!torch::isfinite(out).all().item<bool>()) {
        return false;
    }
    if (!torch::isfinite(ref).all().item<bool>()) {
        return torch::allclose(out, ref, tol, tol);
    }
    const double scale = ref.abs().max().item<double>();
    if (scale == 0.0) {
        return torch::allclose(out, ref, tol, tol);
    }
    return torch::allclose(out / scale, ref / scale, tol, tol);
}

constexpr float kTol = 1e-2f;
constexpr int kWarmup = 5;
constexpr int kTrials = 10;

const float kOffsets[] = {0.0f, 10.0f};
constexpr int64_t kShape = 2048;

// TODO(new operator): replace with this operator's fixed shape.
constexpr int64_t kB = 128;
constexpr int64_t kD1 = kShape;
constexpr int64_t kD2 = 256;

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
    // TODO(new operator): build every input tensor with input(...).
    auto X = input({kB, kD1, kD2}, offset);
    // TODO(new operator): replace with the operator's reference.
    auto ref = X.sum({1}, true);
    auto out = torch::empty_like(ref);
    kb_poison(out);
    // TODO(new operator): pass every input and the shape arguments.
    launch_gpu_implementation(
        out.data_ptr(), X.data_ptr(), kB, kD1, kD2);
    cudaDeviceSynchronize();

    if (kb_close(out, ref, kTol)) {
        return true;
    }
    std::printf("FAIL B=%lld,D1=%lld,D2=%lld offset=%g maxdiff=%g\n",
                (long long)kB, (long long)kD1, (long long)kD2, offset,
                (out - ref).abs().max().item<float>());
    return false;
}

double bench() {
    auto X = input({kB, kD1, kD2}, 0.0f);
    auto ref = X.sum({1}, true);
    // bench() may use zeros: the timing path does not check coverage.
    auto out = torch::zeros_like(ref);

    for (int i = 0; i < kWarmup; ++i) {
    launch_gpu_implementation(
        out.data_ptr(), X.data_ptr(), kB, kD1, kD2);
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
        out.data_ptr(), X.data_ptr(), kB, kD1, kD2);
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
    std::snprintf(key, sizeof(key), "B=%lld,D1=%lld,D2=%lld", (long long)kB, (long long)kD1, (long long)kD2);
    std::snprintf(params, sizeof(params), "{\"B\":%lld,\"D1\":%lld,\"D2\":%lld}", (long long)kB, (long long)kD1, (long long)kD2);
    // TODO(new operator): update the bytes formula and ncu_argv.
    const long long bytes = ((long long)kB * kD1 * kD2 * 4LL +
                (long long)kB * kD2 * 4LL);
    std::printf(
        "BENCH_LINE {\"key\":\"%s\",\"e2e_ms\":%.6f,\"params\":%s,"
        "\"bytes\":%lld,\"ncu_argv\":[\"%lld\",\"%lld\",\"%lld\"]}\n",
        key, ms, params, bytes, (long long)kB, (long long)kD1, (long long)kD2);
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
