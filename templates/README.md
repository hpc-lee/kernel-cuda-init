# 新算子任务契约（level1-oneshape）

本目录是**新增算子任务的唯一模板**。新算子必须复制对应模板并保留全部校验逻辑；
不得自行简化 `driver.cpp` 的验证部分。

## 1. 目录与文件

```
level1-oneshape/<三位编号>_<算子名>/
  init.cu          # 待优化的 CUDA 实现
  driver.cpp       # 正确性校验 + 性能测量
  ncu_driver.cpp   # NCU profiling 专用入口
```

- 编号连续，算子名对齐 KernelBench Level 1 语义。
- 三个文件必须齐全，`launch_gpu_implementation` 的签名在三处保持一致。

## 2. init.cu：被优化的算子实现

- 只导出 `launch_gpu_implementation(...)`，不得依赖 driver 里的辅助函数。
- **必须写满 `output` 的每一个元素**；不允许依赖 driver 预置的 0。
- **必须使用全部输入**；不允许按步长抽样/欠采样后再放大。
- fp32 语义：必须对完整有限值域正确；禁止用 fp16/bf16 伪装 fp32。
- 计时窗口内不得把工作移出（如延迟同步、把计算留给后续调用）。
- 允许的优化：向量化、共享内存、tiling、warp 原语、寄存器优化等。

## 3. driver.cpp：正确性与性能契约

复制 `templates/driver_elementwise.cpp`（逐元素类）或
`templates/driver_reduction.cpp`（reduction-like：norm / loss / pooling / scan /
reduction），替换标注了 `TODO(new operator)` 的部分。必须保留：

1. `kb_close`：先要求输出全部 finite，再按 `max|ref|` 归一化后
   `allclose(out/scale, ref/scale, kTol, kTol)`；这是相对 + 绝对下限。
2. `verify()` 的输出必须 `torch::empty_like(ref)` + `kb_poison(out)`：
   浮点填 NaN，整数填 `INT64_MIN`。未写位置保持毒值即判失败。
3. 整数输出（Argmax/Argmin 等）在 launch 后必须拒绝残留哨兵
   `std::numeric_limits<int64_t>::min()`：
```cpp
if ((out == std::numeric_limits<int64_t>::min()).any().item<bool>()) {
    std::printf("FAIL sentinel left in output\n");
    return false;
}
if (out.equal(ref)) {
    return true;
}
```
4. 标准用例：至少 2 个 offset（0、10）；缩放用例：1e5 与 1e-9
   （会溢出的算子可只保留 1e-9，并在代码注释说明原因）。
5. reduction-like 算子必须再加 3 个 `KB_SPIKE` 用例：每 16 个元素一个尖峰
   （相位随 trial 变化）+ 每个 trial 一个随机位置的极端尖峰；`Min` 用负尖峰。
   三个用例计入 `passed/total`。
6. `main()` 成功时打印 `passed: N/N checks`，失败时打印 `failed: ...` 并返回非零。
7. 性能测量固定为 5 次 warmup + 10 次计时，取中位数；`bench()` 的输出可以用
   `torch::zeros_like`（计时路径不做毒值检查）。
8. 必须输出 `BENCH_LINE`：
   `{"key":..., "e2e_ms":..., "params":..., "bytes":..., "ncu_argv":[...]}`。

## 4. ncu_driver.cpp：profiling 入口

复制 `templates/ncu_driver.cpp`：
- 从 `argv` 接收形状，固定 shape 与输入；
- 只 launch 一次并检查 `cudaDeviceSynchronize` 的错误；
- 不做正确性判断，不打印 `BENCH_LINE`。

## 5. 新增算子提交前检查清单

- [ ] 三个文件齐全，`launch_gpu_implementation` 签名一致
- [ ] `verify()` 使用 `empty_like` + `kb_poison`，未写位置会失败
- [ ] 整数输出有哨兵检查
- [ ] reduction-like 有 3 个 `KB_SPIKE` 用例
- [ ] `passed: N/N checks` 与 `BENCH_LINE` 输出正常
- [ ] 100 seed 回归通过（`docs/evidence/check_seeds.py`）
- [ ] 抽样作弊、漏写作弊内核均被拒绝
