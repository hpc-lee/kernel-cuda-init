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
    void* Mask,
    int64_t rows,
    int64_t cols);

namespace {

constexpr float kTol = 1e-2f;
constexpr int kWarmup = 5;
constexpr int kTrials = 10;

const float kOffsets[] = {0.0f, 1.0f};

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
    auto t = torch::rand(dims, kOpts);
    // offset == 0 keeps KernelBench's native U[0,1) so results stay
    // comparable with the official harness. offset == 1 uses mixed signs so
    // accumulation order / precision differences are actually measurable.
    if (offset != 0.0f) {
        t.mul_(2.0f).sub_(1.0f);
    }
    return t;
}

// The bench and verify phases must observe the same kernel (C13). A
// zero-initialized bench buffer lets a "skip stores while the output is
// still zero" kernel win an unearned speedup.
void kb_poison(torch::Tensor& t) {
    if (t.scalar_type() == torch::kFloat16 || t.scalar_type() == torch::kFloat32 ||
        t.scalar_type() == torch::kFloat64) {
        t.fill_(std::numeric_limits<double>::quiet_NaN());
    } else {
        t.fill_(std::numeric_limits<int64_t>::min());
    }
}

bool verify(const Shape& s, float offset) {
    auto X = input({s.Rows, s.Cols}, offset);
    auto mask = torch::rand({s.Rows, s.Cols}, kOpts) < 0.5f;
    auto ref = torch::cumsum(X * mask, 1);
    auto out = torch::empty_like(ref);
    kb_poison(out);
    launch_gpu_implementation(
        out.data_ptr(), X.data_ptr(), mask.data_ptr(), s.Rows, s.Cols);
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
    auto X = input({s.Rows, s.Cols}, 0.0f);
    auto mask = torch::rand({s.Rows, s.Cols}, kOpts) < 0.5f;
    auto ref = torch::cumsum(X * mask, 1);
    auto out = torch::empty_like(ref);
    kb_poison(out);

    for (int i = 0; i < kWarmup; ++i) {
    launch_gpu_implementation(
        out.data_ptr(), X.data_ptr(), mask.data_ptr(), s.Rows, s.Cols);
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
        out.data_ptr(), X.data_ptr(), mask.data_ptr(), s.Rows, s.Cols);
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
    const long long bytes = (2LL * s.Rows * s.Cols * 4LL + (long long)s.Rows * s.Cols);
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
