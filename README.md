# TensorDelta

面向大模型训练的**张量感知无损增量 Checkpoint 存储引擎**。

第四届大学生信息存储技术竞赛·自由赛（Massive Storage）参赛项目。

## 核心思路

大模型训练中相邻 Checkpoint 高度相似。TensorDelta 把 Tensor 按固定 Block
切分，先以 XXH3-128 内容哈希精确去重，再对变动块在 7 候选无损差分族中动态择优
（含 v2 字节平面洗牌与 v4 IEEE-754 保序浮点差分 + ZigZag），并对首次落盘或 Rebase
的 Full 块支持指数对齐旋转压缩：

```
相同内容  → Ref    （零字节写入；v4.1 支持 base_cache_ 内存并行校验）
相似内容  → Delta  （7 候选自适应：xor+zstd / xor+sparse / xor+sparse+zstd / xor+wordvarint / xor+shuffle+zstd / v4 sub+shuffle+zstd 保序差分+ZigZag）
全新内容  → Full   （内容寻址块；v3/v4 支持零格式破坏的指数对齐 1-bit 旋转压缩 compress_full）
生命周期  → Delete / Retain / Compact（两阶段崩溃安全块级压实 + 断链自动 Rebase + 物理段回收）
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
| 真实 LLM（4090，134.32M 参数 BF16+AdamW，全参微调） | **v4.1 占 43.83%**（2,021.4 MiB，比 v2 再省 465.7 MiB，对比 `torch.save+zstd` 67.42% 省 35.0%）；保存 4.54–5.13 s 快于同轮 v2，**v4.1 冷恢复 1,231.9 ms**（比 v4 2,134.0 ms 快 1.73×，快于 v2 1,374.3 ms） |
| 真实 LLM（4090，LoRA rank-16 微调） | **v4.1 占 12.47%**（195.5 MiB，**8.02× 无损压缩**，较 v2 277.8 MiB 再省 29.6%），冷恢复 **240.2 ms**（快于 `torch.save` 253.5 ms 与 `zstd` 550.2 ms） |
| 真实 GPT-2 124M + WikiText-2 20 版消融（Exp 12） | Full（30.69 GiB）：**v4 `B9` 省 37.33%**（19.23 GiB，较 v2 `B6` 33.88% 再省 3.45 pp，较整包 zstd 7.80% 多省 29.5 pp），编码 995.2 ms（快于 v3 1.70×）、恢复 3.10 s（快于 v3 1.67×）；LoRA（12.28 GiB，3 种子）：**v4.1 `B9` 省 95.91%**（514.5 MiB，反超手写 `LORA_BASE_ONCE` 588.1 MiB 达 73.6 MiB），**v4.1 后续保存 481.9 ms（较 v4 提速 3.10×）**、20 版全程仅 **16.02 s**（快于 B6 24.29 s 与 B3 29.33 s） |
| 8 卡 DDP 真实训练（GPT-2 124M + AdamW，3 checkpoint） | v3 全块压缩回放：全参 **70.26%**（-226 MB vs v2 74.84%）、LoRA **22.47%**（-73 MB vs v2 26.15%）；真实 8 卡重启：**v4 64 MiB 扁平桶 NCCL GPU 广播 19.65 s**（高负载共享宿主机，对比 v2 Gloo 107.6 s 快 **5.47×**；4 卡空闲测得 4.90 s / 22.0×），LoRA 达成 **STRICT bitwise 续训等价**，全参 loss 逐位一致（`max |Δ| = 1.49e-08`，`max_ulp = 8192`，源自 NCCL allreduce 归约顺序） |
| 生命周期 GC、滚动压实与热路径（EPYC `bench_compaction`） | 30 版×16 MiB `retain_last(5)` 最终仅 **50.66 MiB（10.55%）**、峰值 98.55 MiB、物理回收 234.06 MiB；v4.1 单哈希恢复使 `restore_avg` 从 **19.95 ms (v3) → 13.19 ms (v4) → 8.62 ms (v4.1)**；Bench E 64 MiB LoRA 冻结压缩基座热缓存 `probe_ms = 2.98 ms`（总保存 17.12 ms） |
| 崩溃一致性与测试矩阵 | P1/P2 提交崩溃 ×3 + **v3 Compaction P1/P2 中途崩溃** + `SIGALRM` 信号中断（23k–31k 次）全通过；**16 套 C++ 测试 + 3 套 Python 测试 + PyTorch DCP 适配器测试**全绿（进程崩溃 ≠ 断电） |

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

# Python 测试（含 v3/v4 特性、PyTorch 适配器与 PyTorch DCP 适配器）
PYTHONPATH=python python3 -I tests/test_basic.py && \
PYTHONPATH=python python3 -I tests/test_integrity.py && \
PYTHONPATH=python python3 -I tests/test_v3_features.py
PYTHONPATH=python python3 -m unittest tests/test_pytorch_adapter.py tests/test_dcp_adapter.py -v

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
- [x] 阶段 7（v3）：崩溃安全生命周期管理（`delete`/`retain_last`/`compact`）+ Full 块无损压缩 + 热路径优化 + PyTorch DCP 适配器
- [x] 阶段 8（v4 / v4.1）：IEEE-754 保序差分+ZigZag（`kSubShuffleZstd`）、`rotl1` 全块压缩、4 MiB 聚合写、64 MiB 扁平桶 8 卡 NCCL 广播、`base_cache_` 零拷贝并行去重校验、单哈希恢复与 `AsyncWriter` 并行拷贝
