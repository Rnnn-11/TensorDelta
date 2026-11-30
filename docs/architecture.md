# TensorDelta 系统架构

## 总体分层

```
┌──────────────────────────────────────────────────────────────────┐
│ 第一层  Python / PyTorch 接口                                     │
│   torch.nn.Module / state_dict / numpy dict                       │
│   python/tensordelta/{sdk, torch_adapter, checkpoint}.py          │
│       │ ctypes (零拷贝张量指针数组 + TSV 元数据)                    │
├───────▼──────────────────────────────────────────────────────────┤
│ 第二层  C++ 核心引擎 (libtensordelta.so / tensordelta_core.a)     │
│   ┌────────────┐  ┌──────────────────────────────────────────┐   │
│   │ AsyncWriter │  │ Engine: save / restore / list            │   │
│   │ 暂存→有界队列│─▶│  分块 block → 哈希 hash → 去重 probe     │   │
│   │ →后台 worker │  │  → 自适应差分 delta (full/zstd/sparse/   │   │
│   │ →fsync/提交  │  │    sparse+zstd) → 写入 → 原子提交        │   │
│   └────────────┘  └──────────────────────────────────────────┘   │
│   codec (zstd/稀疏)   manifest (v2, XXH64 校验, 原子 rename)      │
├──────────────────────────────────────────────────────────────────┤
│ 第三层  文件存储层 (POSIX)                                         │
│   <root>/manifest.bin        唯一事实来源, 提交点                  │
│   <root>/blocks/seg_*.tds    内容块段文件 (内容寻址, 去重)         │
│   <root>/deltas/seg_*.tds    差分载荷段文件                        │
├──────────────────────────────────────────────────────────────────┤
│ 第四层  Benchmark / 实验 (bench_baseline, bench_delta,            │
│         bench_async, bench_torch; scripts/run_experiments.sh)     │
└──────────────────────────────────────────────────────────────────┘
```

## 保存路径（sync）

```
TensorData[] ──分块──▶ BlockRef[] ──XXH3-128──▶ BlockId[]
     │
     ├─ probe: 哈希命中? ──全字节比较确认──▶ Ref（不写盘）
     │
     ├─ enable_delta 且上一版本同(tensor,块号)存在?
     │     └─ 解析基块(走增量链, 逐层哈希验证) + 基块缓存
     │        收集 EncodeTask ──▶ 并行编码线程池(块间独立,
     │        encode_threads 可配) ──▶ encode_delta: 计算 XOR,
     │        比较 5 种编码实际大小（full/zstd/sparse/sparse+zstd/
     │        wordvarint），支持联合代价权重与预测门控
     │        最优者比 full 小 ≥2% 且链深≤上限 ──▶ Delta（批量写差分载荷）
     └─ 否则 ──▶ Full（批量写入内容段, fsync）
                    │
     seal segment ▶ 追加 CheckpointEntry ▶ manifest.tmp
                    ▶ fsync(tmp) ▶ rename ▶ fsync(dir)   ← 原子提交点
```

## 恢复路径

```
checkpoint_id ──▶ manifest 中该版本的 BlockEntry 列表
    每块:
      Full  ──▶ 按 manifest 位置读取 ──▶ 校验 content_id
      Ref   ──▶ 内容索引定位 ──▶ 读取 ──▶ 校验
      Delta ──▶ 递归解析基块(cp-1, 同名同块号)
                ├── 校验 base_id == 基块 content_id（防漂移）
                ├── 读取差分载荷 ──▶ 校验 payload_id
                └── 解码 + XOR ──▶ 校验 content_id   ← 最终完整性门
```

## 异步路径（训练不阻塞）

```
训练线程: stage(name, tensors)  = 深拷贝到暂存区（仅 memcpy 时间）
              │
有界队列（深度2 = 双缓冲: 一个在写盘, 下一个在暂存; 满则背压阻塞）
              │
后台 worker: 完整走上面的保存路径 → fsync → 原子提交
              │
await(handle) = 阻塞到【持久化确认】（rename + dir fsync 完成）
```

- 提交暂存 ≠ 持久化。训练线程延迟 = stage 的 memcpy；
  持久化延迟由 await/durable 单独度量（实验 5）。
- 崩溃语义：stage 后未提交的任务随进程消失；manifest 永远只指向
  完整提交的版本（crash_recovery 测试验证）。

## 关键设计决策

| 决策 | 理由 |
|---|---|
| 128-bit 内容哈希 + 全字节比较确认 | 哈希碰撞概率 2^-122 量级仍不赌运气；碰撞即硬错误 |
| 先决策后写入 | 只有最终表示需要的字节落盘（"先写后决策"会双倍写差分块） |
| 内容寻址 Ref 与差分正交 | 跨 tensor/版本完全相同的内容零成本；差分只处理"相似" |
| 增量链深度上限 + rebase | 恢复成本有界（实验 4 量化）；链超限自动回 Full |
| Manifest 单文件 + 原子 rename | 提交点明确；崩溃后 store 状态一致（孤儿段无害） |
| 段文件打开只扫描头部 | 打开 O(元数据)；损坏在读取时经哈希校验暴露 |
| POSIX 优先, io_uring 留作扩展 | 任务书要求正确性 > 先进性；内核 5.15 支持后续可加 |

## 存储格式摘要

- **Segment 条目**：`id_lo(8) id_hi(8) size(8) payload`；文件头 `TDSG+版本`。
  id = payload 的 XXH3-128（内容段=块内容哈希；差分段=载荷哈希，兼校验）。
- **Manifest v2**：`TDMD | 版本 | seq | body大小 | body XXH64`，body 含
  全部 Checkpoint 的块级记录（84B/块：kind/strategy/content_id/位置/
  payload_id/base_id/chain_depth/raw_size）。
- 块三态：`Full`（内容段位置）/ `Ref`（内容索引解析）/ `Delta`
  （差分段位置 + 基 content_id + 链深）。
