#include <torch/torch.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

void launch_gpu_implementation(
    void* output,
    void* Q,
    void* K,
    void* V,
    int64_t B,
    int64_t H,
    int64_t S,
    int64_t E);

namespace {

constexpr float kTol = 1e-2f;
constexpr int kWarmup = 5;
constexpr int kTrials = 10;

const float kOffsets[] = {0.0f, 1.0f};
constexpr int64_t kShape = 2048;

constexpr int64_t kB = 2;
constexpr int64_t kH = 4;
constexpr int64_t kS = kShape;
constexpr int64_t kE = 64;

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
    auto Q = input({kB, kH, kS, kE}, offset);
    auto K = input({kB, kH, kS, kE}, offset);
    auto V = input({kB, kH, kS, kE}, offset);
    auto scores = torch::matmul(Q, K.transpose(-2, -1)) *
                  (1.0f / std::sqrt(static_cast<float>(kE)));
    auto ref = torch::matmul(torch::softmax(scores, -1), V);
    auto out = torch::zeros_like(ref);
    launch_gpu_implementation(
        out.data_ptr(), Q.data_ptr(), K.data_ptr(), V.data_ptr(),
        kB, kH, kS, kE);
    cudaDeviceSynchronize();

    if (torch::allclose(out, ref, kTol, kTol)) {
        return true;
    }
    std::printf("FAIL B=%lld,H=%lld,S=%lld,E=%lld offset=%g maxdiff=%g\n",
                (long long)kB, (long long)kH, (long long)kS, (long long)kE,
                offset, (out - ref).abs().max().item<float>());
    return false;
}

double bench() {
    auto Q = input({kB, kH, kS, kE}, 0.0f);
    auto K = input({kB, kH, kS, kE}, 0.0f);
    auto V = input({kB, kH, kS, kE}, 0.0f);
    auto scores = torch::matmul(Q, K.transpose(-2, -1)) *
                  (1.0f / std::sqrt(static_cast<float>(kE)));
    auto ref = torch::matmul(torch::softmax(scores, -1), V);
    auto out = torch::zeros_like(ref);

    for (int i = 0; i < kWarmup; ++i) {
    launch_gpu_implementation(
        out.data_ptr(), Q.data_ptr(), K.data_ptr(), V.data_ptr(),
        kB, kH, kS, kE);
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
        out.data_ptr(), Q.data_ptr(), K.data_ptr(), V.data_ptr(),
        kB, kH, kS, kE);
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
    std::snprintf(key, sizeof(key), "B=%lld,H=%lld,S=%lld,E=%lld", (long long)kB, (long long)kH, (long long)kS, (long long)kE);
    std::snprintf(params, sizeof(params), "{\"B\":%lld,\"H\":%lld,\"S\":%lld,\"E\":%lld}", (long long)kB, (long long)kH, (long long)kS, (long long)kE);
    const long long bytes = 4LL * kB * kH * kS * kE * 4LL;
    std::printf(
        "BENCH_LINE {\"key\":\"%s\",\"e2e_ms\":%.6f,\"params\":%s,"
        "\"bytes\":%lld,\"ncu_argv\":[\"%lld\",\"%lld\",\"%lld\",\"%lld\"]}\n",
        key, ms, params, bytes, (long long)kB, (long long)kH, (long long)kS, (long long)kE);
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
