# kernel-cuda-init

KernelBench Level 1 算子的 CUDA 实现，每个算子提供两种形态：

- `level1/` — **多 shape 版**：用 `kShapes[]` 数组扫描多个尺寸（128/256/512/1000/1024/2048/4096）
- `level1-oneshape/` — **单 shape 版**：`constexpr int64_t kShape = 2048`，适用于 NCU profiling 的固定输入

## 每个算子的文件

| 文件 | 作用 |
|------|------|
| `init.cu` | CUDA kernel 实现，导出 `launch_gpu_implementation` |
| `driver.cpp` | 多 shape 驱动：正确性校验 + 性能基准，输出 `BENCH_LINE` |
| `ncu_driver.cpp` | NCU profiling 专用驱动：固定 shape，供 `ncu` 采样 |

## 驱动行为

- **精度**：float32，容差 `kTol = 1e-2`
- **正确性校验**：多组输入 + offset（0.0 / 10.0）对比 libtorch 参考实现
- **性能测量**：5 次 warmup + 10 次计时，取中位数
- **输出格式**：`BENCH_LINE {"key":..., "e2e_ms":..., "params":..., "bytes":..., "ncu_argv":[...]}`

## 编译运行

```bash
# 以 level1/001 为例
nvcc -c init.cu -o init.o -arch=sm_80
g++ driver.cpp init.o -o run \
    -I$(TORCH_HOME)/include -I$(TORCH_HOME)/include/torch/csrc/api/include \
    -L$(TORCH_HOME)/lib -ltorch -ltorch_cuda -ltorch_cpu -lc10 -lc10_cuda \
    -L$(CUDA_HOME)/lib64 -lcudart
./run
```

输出 `passed: N/N checks` 及每个 shape 的 `BENCH_LINE`。

## 进度

| 级别 | 状态 |
|------|------|
| level1 (多 shape) | 001-100 完成 |
| level1-oneshape (单 shape) | 001-100 完成 |

## 新算子任务

新增算子必须遵守 `templates/README.md` 的契约，从 `templates/` 复制
`driver.cpp`（逐元素或 reduction-like）、`init.cu` 和 `ncu_driver.cpp`
骨架，并保留输出毒值覆盖、整数哨兵、缩放用例与尖峰用例。

## 算子语义

对齐 [KernelBench](https://github.com/ScalingIntelligence/KernelBench) 官方 Level 1 定义，CUDA 实现为自研。
