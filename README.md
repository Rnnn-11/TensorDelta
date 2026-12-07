# TensorDelta

面向大模型训练的**张量感知无损增量 Checkpoint 存储引擎**。

第四届大学生信息存储技术竞赛·自由赛（Massive Storage）参赛项目。

## 核心思路

大模型训练中每步保存的 Checkpoint 之间高度相似。TensorDelta 将 Tensor 按
Block 切分、以内容哈希精确去重，并对相邻版本的块做 XOR 差分 + 自适应无损
编码（Zstd / 稀疏编码 / 全量回退），以降低存储开销和保存等待时间：

```
相同内容  → Ref    （零字节写入）
相似内容  → Delta  （自适应选择 xor+zstd / xor+sparse / xor+sparse+zstd / xor+wordvarint / xor+shuffle+zstd / v4 sub+shuffle+zstd 保序差分+ZigZag）
全新内容  → Full   （内容寻址块；v3/v4 支持零格式破坏的指数对齐旋转压缩 compress_full）
生命周期  → Delete / Retain / Compact（崩溃安全块级压缩整理 + 断链自动 Rebase + 物理段回收）
```

配合面向训练的异步持久化：训练线程只做一次 memcpy，后台完成
写入、同步段及目录，再原子提交 Manifest。只有目录同步成功后，
`await` 才确认持久化。同一存储目录一次只允许一个引擎打开。
若 Manifest 已重命名但目录同步失败，保存会报错，调用方须关闭并重开存储，
再检查该版本是否可用。

注：`stage()` 阻塞等待容量期间，其他线程对同一张量的修改可能被
拷贝进快照；单训练线程顺序调用不受影响（详见 async_writer.hpp 注释）。

## 实测结果（详见 docs/experiments.md，全部真实测量 + 逐字节校验）

| 场景 | 结果 |
|---|---|
| 合成负载 10 版本 × 128 MiB（共 1280.6 MiB 逻辑量） | 真·全量重写 1280.7 MiB（100.0%）→ 仅去重 146.6 MiB（**-88.6%**）→ 加自适应差分 139.4 MiB（**-89.1%**）。空间收益的主要来源是**去重**，差分在此基础上再省 4.9% |
| 真实 PyTorch 训练（17M 参数 × 11 checkpoint，逻辑量 714.4 MiB） | v2 磁盘占用 **65.0%**，首个 checkpoint 保存 0.805 s，后续 10 次平均 **0.688 s**（0.611–0.831 s），11 个版本均通过张量值校验 |
| 异步提交等待（128 MiB，当前数据） | 同步保存平均 **280.9 ms**，异步 `stage()` 平均 **58.1 ms**（提交等待 ~4.8×），`await()` 完成平均 345.6 ms。持续高频下流水线端到端 **-13.5%**，见报告实验 5 |
| 增量链深 1→10 | 恢复延迟 28.5→42.7 ms（单线程恢复实测；量化了空间/恢复权衡） |
| 并行编码（3 GiB 负载，4/8/16 线程） | 保存墙钟 -24%~-42%；加速天花板 ~1.7×（串行 fsync 为天花板，详见 docs/parallel_encoding_benchmark.md）；峰值 RSS 10–13 GiB |
| 元数据开销 | 10 版本 manifest.bin 107 KB（≈85 B/块），内存索引 ~0.2 MB |
| 真实 LLM（4090，134.32M 参数 BF16+AdamW，全参微调） | **53.9%**（torch.save+zstd 为 67.4%），保存/恢复同时更快；**三维度全面占优** |
| 真实 LLM（LoRA 微调） | **v2 同步 17.7%** 空间（zstd 的 1/4.3），平均保存 2467→474 ms（**5.2×**）；仅去重模式 18.2% / 296 ms（8.3×）——冻结主干负载的最佳场景 |
| 8 卡 DDP 真实训练（GPT-2 124M + AdamW，3 checkpoint） | 全参 **74.8%**；LoRA **26.2%**（底座一次 474 MiB + adapter 增量 3 版共 19.2 MiB）且后续版保存 **6.6×** 提速；真实 8 卡重启：恢复点逐位精确，**LoRA 达成 STRICT bitwise 续训等价**，全参 loss 逐位一致（最终状态最大绝对误差 1.49e-08、真 ULP 最大 8192，源于 NCCL allreduce 归约顺序），见实验 11 |
| 崩溃一致性 | rename 前 / rename 后 fsync 前 / 反复崩溃 ×3 / **v3 Compaction 中途崩溃（P1/P2）**注入测试通过；孤儿段与死段自动回收。进程崩溃 ≠ 断电（诚实边界） |

## 架构（分层）

```
Python/PyTorch SDK (ctypes)  →  C++ 核心引擎（分块/哈希/去重/自适应差分/异步写入）
                             →  文件存储层（内容段 + 差分段 + 原子 Manifest）
                             →  Benchmark（bench_baseline / bench_delta /
                                           bench_async / bench_torch）
```

详细设计：`docs/architecture.md`（架构）、`docs/algorithms.md`（算法）、
`docs/experiments.md`（实验）、`docs/development_log.md`（开发日志）。

## 构建（本服务器）

```bash
/usr/local/bin/cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
/usr/local/bin/cmake --build build -j16
```

注意：`~/.local/bin/cmake` 在本机是损坏的 pip 脚本，请使用 `/usr/local/bin/cmake`。

依赖：GCC ≥ 9（C++17）、CMake ≥ 3.16、系统 libzstd；xxHash v0.8.2 已以单头
文件 vendoring 在 `cpp/third_party/xxhash/`；Python SDK 需要 numpy
（PyTorch 可选，仅 torch 接口需要）。

## 测试 / 演示 / 实验

```bash
# C++ 单元测试（16 套，支持任意 Linux 环境，默认自动回退 /tmp/tensordelta_tests）
for t in td_test_hash td_test_block td_test_manifest td_test_storage \
         td_test_engine td_test_codec td_test_delta td_test_delta_engine \
         td_test_async td_test_crash_inject td_test_thread_consistency \
         td_test_longrun_memory td_test_eintr td_test_full_compress \
         td_test_compaction td_test_ordsub; \
do ./build/$t; done

# v3 生命周期回收 + Full 块压缩 + 热路径优化微基准
./build/bench_compaction

# 演示（无参数自动选择可用目录）
./build/demo_mvp     # 块级去重
./build/demo_delta   # 自适应差分
python3 -I python/examples/pytorch_demo.py                  # 真实 PyTorch 训练保存/恢复

# Python 测试
python3 -I tests/test_basic.py && python3 -I tests/test_integrity.py && python3 -I tests/test_v3_features.py

# 性能实验（可复现；写入 results/）
bash scripts/run_experiments.sh
python3 scripts/make_charts.py     # 生成 results/figures/ 图表
```

## 项目进度

- [x] 阶段 0：环境检查（`docs/environment_report.md`）
- [x] 阶段 1：基础存储 MVP（分块/去重/Manifest/恢复）
- [x] 阶段 2：XOR 增量算法与自适应编码（`docs/algorithms.md`）
- [x] 阶段 3：异步写入（双缓冲 + 崩溃恢复测试）
- [x] 阶段 4：PyTorch 集成（ctypes C API + Python SDK）
- [x] 阶段 5：性能实验（6 组实验，全部分析见 `docs/experiments.md`）
- [x] 阶段 6：竞赛交付（架构文档 / 实验报告 / 图表 / 答辩提纲）
