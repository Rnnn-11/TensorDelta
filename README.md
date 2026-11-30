# TensorDelta

面向大模型训练的**张量感知无损增量 Checkpoint 存储引擎**。

第四届大学生信息存储技术竞赛·自由赛（Massive Storage）参赛项目。

## 核心思路

大模型训练中每步保存的 Checkpoint 之间高度相似。TensorDelta 将 Tensor 按
Block 切分、以内容哈希精确去重，并对相邻版本的块做 XOR 差分 + 自适应无损编码
（稀疏编码 / Zstd / 全量回退），以降低存储开销和保存等待时间。

## 架构（分层）

```
Python/PyTorch SDK  →  C++ 核心引擎（分块/哈希/去重/XOR差分/自适应编码/异步写入）
                    →  文件存储层（Segment Block 文件 + 原子 Manifest + 版本管理）
                    →  Benchmark（空间/延迟/吞吐/正确性）
```

详细设计见 `docs/`。

## 构建（本服务器）

```bash
/usr/local/bin/cmake -S . -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo
/usr/local/bin/cmake --build build -j16
```

注意：`~/.local/bin/cmake` 在本机是损坏的 pip 脚本，请使用 `/usr/local/bin/cmake`。

依赖：GCC ≥ 9（C++17）、CMake ≥ 3.16、系统 libzstd（1.4.4）；xxHash v0.8.2
已以单头文件形式 vendoring 在 `cpp/third_party/xxhash/`，无需安装。

## 运行测试与演示

```bash
./build/td_test_hash && ./build/td_test_block && ./build/td_test_manifest \
  && ./build/td_test_storage && ./build/td_test_engine   # 单元测试
./build/demo_mvp /tmp/td_demo_store                      # MVP 演示
./build/bench_baseline /tmp/td_bench 128 10 1024         # 基线基准
```

## 项目进度

- [x] 阶段 0：环境检查（`docs/environment_report.md`）
- [x] 阶段 1：基础存储 MVP（分块/去重/Manifest/恢复，103 项断言 + 基线基准）
- [x] 阶段 2：XOR 增量算法与自适应编码（8 套 198 项断言，docs/algorithms.md）
- [ ] 阶段 3：异步写入（进行中：AsyncWriter + 有界队列 + 崩溃恢复测试）
- [ ] 阶段 4：PyTorch 集成
- [ ] 阶段 5：性能实验
- [ ] 阶段 6：竞赛交付
