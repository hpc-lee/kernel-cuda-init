#include <torch/torch.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

void launch_gpu_implementation(
    void* output,
    void* A,
    void* B,
    int64_t batch,
    int64_t M,
    int64_t K,
    int64_t N);

namespace {

constexpr float kTol = 1e-2f;
constexpr int kWarmup = 5;
constexpr int kTrials = 10;

const float kOffsets[] = {0.0f, 10.0f};

struct Shape {
    int64_t Batch;
    int64_t M;
    int64_t K;
    int64_t N;
};

const Shape kShapes[] = {
    {32, 256, 512, 128},
    {32, 256, 512, 256},
    {32, 256, 512, 512},
    {32, 256, 512, 1000},
    {32, 256, 512, 1024},
    {32, 256, 512, 2048},
    {32, 256, 512, 4096}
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
    auto A = input({s.Batch, s.M, s.K}, offset);
    auto B = input({s.Batch, s.K, s.N}, offset);
    auto ref = torch::bmm(A, B);
    auto out = torch::zeros_like(ref);
    launch_gpu_implementation(
        out.data_ptr(), A.data_ptr(), B.data_ptr(), s.Batch, s.M, s.K, s.N);
    cudaDeviceSynchronize();

    if (torch::allclose(out, ref, kTol, kTol)) {
        return true;
    }
    std::printf("FAIL Batch=%lld,M=%lld,K=%lld,N=%lld offset=%g maxdiff=%g\n",
                (long long)s.Batch, (long long)s.M, (long long)s.K,
                (long long)s.N, offset,
                (out - ref).abs().max().item<float>());
    return false;
}

double bench(const Shape& s) {
    auto A = input({s.Batch, s.M, s.K}, 0.0f);
    auto B = input({s.Batch, s.K, s.N}, 0.0f);
    auto ref = torch::bmm(A, B);
    auto out = torch::zeros_like(ref);

    for (int i = 0; i < kWarmup; ++i) {
    launch_gpu_implementation(
        out.data_ptr(), A.data_ptr(), B.data_ptr(), s.Batch, s.M, s.K, s.N);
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
        out.data_ptr(), A.data_ptr(), B.data_ptr(), s.Batch, s.M, s.K, s.N);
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
    std::snprintf(key, sizeof(key), "Batch=%lld,M=%lld,K=%lld,N=%lld", (long long)s.Batch, (long long)s.M, (long long)s.K, (long long)s.N);
    std::snprintf(params, sizeof(params), "{\"Batch\":%lld,\"M\":%lld,\"K\":%lld,\"N\":%lld}", (long long)s.Batch, (long long)s.M, (long long)s.K, (long long)s.N);
    const long long bytes = ((long long)s.Batch * s.M * s.K + (long long)s.Batch * s.K * s.N +
                (long long)s.Batch * s.M * s.N) * 4LL;
    std::printf(
        "BENCH_LINE {\"key\":\"%s\",\"e2e_ms\":%.6f,\"params\":%s,"
        "\"bytes\":%lld,\"ncu_argv\":[\"%lld\",\"%lld\",\"%lld\",\"%lld\"]}\n",
        key, ms, params, bytes, (long long)s.Batch, (long long)s.M, (long long)s.K, (long long)s.N);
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
