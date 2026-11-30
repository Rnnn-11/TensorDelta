# TensorDelta 算法设计（阶段 2）

## 1. 问题定义

对相邻版本的块 `A`（旧）与 `B`（新），系统需要选择一种**无损**表示，使
存储开销最小，同时恢复时必须能逐字节还原 `B` 并通过内容哈希校验。

## 2. XOR 差分基础

```
delta_raw = A XOR B        （逐字节异或）
恢复:      B = A XOR delta_raw
```

XOR 差分的性质：

- `A == B` 时 `delta_raw` 全零 → 但这种情况应走去重（Ref），不进入差分。
- `A` 与 `B` 大部分相同时，`delta_raw` 大部分为零 → 可被稀疏/压缩编码利用。
- **`A` 与 `B` 是相互独立的随机数据时，`delta_raw` 也是随机的** → 任何编码都
  无法获益，甚至比直接存 `B` 更大（编码器有帧头/游程表开销）。
  这是"不能假设浮点小幅变化必产生稀疏 XOR"的根据：见 §4.2。

## 3. 编码策略

设块大小为 `n`。对 `delta_raw` 有五种候选表示：

| 策略 | 编码 | 恢复路径 | 适用场景 |
|---|---|---|---|
| `full` | 直接存 `B`（内容寻址） | 读块 + 校验哈希 | 无合适基、或差分不可压缩 |
| `xor+zstd` | `zstd(delta_raw)` | 解压 + XOR | 差分有大尺度重复结构 |
| `xor+sparse` | 非零游程列表 `(off,len,bytes)*` | 稀疏还原 + XOR | 少数字节被改动 |
| `xor+sparse+zstd` | `zstd(sparse(delta_raw))` | 解压 + 稀疏还原 + XOR | 游程表本身可压缩 |
| `xor+wordvarint` | 连续字 XOR + varint（FPC 启发的简化实现，非经典 FPC） | 逐字 varint 还原 + XOR | 字间差值幅度小（尾数漂移） |

稀疏格式：`[u32 n_runs]` + 每游程 `[u64 off][u32 len][len 字节]`；
被 <16 字节零间隙分隔的游程会合并（`sparse_gap` 参数）。

复杂度：切分/哈希 O(n)；XOR O(n)；稀疏编码 O(n)；zstd O(n)（级别 3）；
决策总计每变更块 O(n)，常数项为多次遍历。恢复时增量链深度 `d` 的块需要
O(d·n) 时间与 O(n) 附加内存（递归解析逐层应用 XOR）。

## 4. 自适应决策

### 4.1 决策规则（engine.cpp）

对每个非去重块，按以下顺序决定表示：

1. **Ref（去重）优先**：`probe` = 哈希命中 + 全字节比较确认。内容寻址的
   全局去重优先于差分（同一内容可能出现在任意 tensor/版本）。
2. **Delta 候选评估**：需要上一 Checkpoint 同一 `(tensor, block index)` 存在
   且大小一致。计算三种差分编码的实际大小，取最小者与 `full`（大小 = n）
   竞争。**只有当最优差分编码比 full 小 ≥ `min_gain`（默认 2%）时才采用**，
   否则回退 full。该 2% 增益门槛覆盖了元数据开销（块记录 ~84B）与解码
   CPU 成本的摊销。
3. **链深约束**：若采用 Delta 且基块本身是 Delta，则 `chain_depth =
   base.chain_depth + 1`；超过 `max_chain_depth`（默认 10）时强制 full
   （"rebase"），保证恢复成本有界。
4. **写入路径**：只有最终表示需要的字节才落盘——Ref 不写、Delta 只写
   编码后的 payload（独立 delta segment）、Full 写原始内容。
   **先决策后写入**是空间效率的关键（v1 原型曾"先写后决策"导致 delta 块
   的原始内容也被写入，已在阶段 2 修正）。

边界情形：
- 基块字节 == 新块字节但基块本身是 Delta 表示（原始内容不在 content store，
  probe 不命中）：存为 Full，使其成为可 Ref 的内容。
- tensor 形状/大小变化：无对齐基块 → Full。
- `force_strategy` 实验开关：绕过决策，强制某策略（仅用于 §6 实验）。

### 4.2 浮点数据与 XOR 的实证特性

用真实数值实验验证决策的必要性（test_delta、demo_delta）：

- **1 字节改动** → `delta_raw` 除 1 字节外全零 → sparse ≈ 17 B（4KiB 块）。
- **少量 float 小幅更新（+0.001·U(-1,1)，模拟小学习率 SGD）** → 每个被改的
  float 的 4 字节几乎全部翻转（尾数变化），但**指数字节大多不变** → XOR
  呈 4 字节周期的稀疏条带，zstd 可压缩到 ~6%（实测 16MiB 模型 5% 参数更新
  → delta payload 232 KiB / 4096 KiB）。sparse 也能编码但游程碎片化，不如 zstd。
- **全部 float 重新随机化** → XOR 后**并非纯随机**：两个有界区间
  U(-1,1) float 的指数与符号位高度相关，XOR 后指数字节大量为零 →
  zstd 仍可压缩约 8%。自适应决策在此场景自动选择 zstd（3786/4096 KiB），
  但增益很小——说明对"完全无关的新数据"，差分价值接近零，靠 min_gain
  门槛可以安全回退 full。
- **独立随机字节流** → XOR 后不可压缩，sparse 编码反而比原数据更大 →
  决策自动回退 full，零额外开销（test_delta::test_dense_random_data_falls_back_to_full）。

## 5. 完整性与恢复

- 每个块的最终字节必须哈希回其 `content_id`（XXH3-128），在
  `resolve_block` 的最后统一校验。任何一层出错都中止恢复并报错。
- Delta payload 本身以其内容哈希为键存入 delta segment，读取时校验
  （损坏在读取时暴露，而非打开存储时——打开只扫描段头，O(元数据)）。
- 增量链解析：`resolve(cp_pos, tensor, bidx)` 递归向前一 Checkpoint 走，
  每层验证 `base_id == base.content_id`（防 manifest 与数据漂移），
  解码后校验 content hash。链深受 `max_chain_depth` 约束。
- 崩溃残尾：segment 扫描遇到不完整条目时截断（content 与 delta 两个
  segment 目录同规则）。

## 6. 实验设计（阶段 5 执行，bench_delta）

同一合成负载（128 MiB 权重，每步局部 2 MiB 更新 + bias 轮换，10 步）：
`full` / `dedup` / `xor+zstd` / `xor+sparse` / `xor+sparse+zstd` / `adaptive`
六种模式对比空间、保存延迟、恢复延迟。所有模式每步恢复逐字节验证。
自适应预期：空间 ≤ 任何单一强制策略；开销为每块多 2 次编码尝试的 CPU。

## 7. 已知限制

- 决策比较的是**存储大小**，未纳入恢复 CPU 成本（决策中记录了编码耗时，
  恢复成本按策略有界：sparse 最快，zstd 次之）。多目标决策留作扩展点。
- 基块选择固定为"上一版本同 (tensor, block index)"，不做跨块/跨 tensor
  相似块搜索（内容寻址 Ref 已覆盖完全相同的情形）。
- 未做增量链的周期性压实（rebase 由 max_chain_depth 隐式完成）。
