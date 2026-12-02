# TensorDelta 开发日志

## 2026-11-30 阶段 0：环境检查

- 完成只读环境检查，产出 `docs/environment_report.md`。
- 结论：服务器适合开发；采用 C++17（GCC 9.4）；构建显式使用 `/usr/local/bin/cmake`
  （`~/.local/bin/cmake` 是损坏的 pip 脚本，不修改）。
- 唯一缺失依赖 xxHash → 采纳源码 vendoring 方案。注：GitHub 直连超时，
  最终通过 pypi 清华镜像下载 `xxhash` sdist（内含官方 xxhash 0.8.2 单头文件）解出。
- 已删除用户确认废弃的空目录 `/data5/ddong/tensoedelta`。
- 预计耗时：约 1.5 小时。

## 2026-11-30 阶段 1：基础存储 MVP

**已完成**：

- 项目骨架（cpp/python/benchmarks/tests/data/results/docs/scripts/tools）。
- 核心模块：
  - `hash.hpp/cpp`：XXH3-128 内容哈希（BlockId，128 位，兼作完整性校验）。
  - `block.hpp/cpp`：定长分块（默认 1 MiB，可配置）。
  - `storage.hpp/cpp`：segment 追加式 Block 文件（`blocks/seg_NNNNNNNN.tds`），
    内容寻址去重（哈希命中后全字节比较确认），重开时重建索引并自动截断崩溃残尾，
    读取时重哈希校验。
  - `manifest.hpp/cpp`：二进制 Manifest（magic + 版本号 + body XXH64 校验和），
    临时文件 + fsync + rename 原子提交，rename 后 fsync 目录。
  - `engine.hpp/cpp`：Save/Restore 编排；恢复时逐块重哈希 + 逐字节组装校验。
- 单元测试 5 套 103 项断言全部通过（含：torn tail 截断、盘上数据损坏检测、
  Manifest CRC 检测、block_size 不一致拒绝、哈希碰撞字节不符报错）。
- `demo_mvp` 演示：3 个版本保存、局部更新 60% 去重、相同数据 100% 去重、
  三版本恢复逐字节一致。
- `bench_baseline` 基线：128 MiB 张量 × 10 版本，1 MiB 块，结果见
  `results/phase1_baseline.csv`（存储空间 11.45% of 逻辑量，97.67% 块去重，
  所有版本恢复逐字节验证 OK，全部真实测量）。

**阶段 1 中发现并修复的问题**：

1. segment 文件头设计了但写入路径遗漏 → 重开存储时索引重建失败并误截断整个
   segment（测试捕获）。已修复：新 segment 首次追加写入 8 字节头；扫描时
   magic/版本不匹配直接报错而非截断。
2. zstd 1.4.4 公共头不导出 `ZSTD_crc32` → Manifest 校验和改用 vendored XXH64。
3. 首版 demo 将改动随机散布于整个张量导致去重率 0%——这是块级去重的真实边界
   （1 MiB 块粒度下，散布改动波及所有块），已改为局部区域更新并如实展示。

**已知限制（留待后续阶段）**：

- 去重确认需读取已存块做全字节比较（阶段 1 正确性优先；阶段 3/优化阶段可加
  最近块缓存）。
- 无 XOR/压缩（阶段 2）；无异步写入（阶段 3）；无 Python SDK（阶段 4）。
- 崩溃恢复测试目前只覆盖"重开时截断残尾"；对提交各阶段 kill 进程的系统化测试
  放在阶段 3。
- 孤儿块：save 在 manifest 提交前中断会留下未引用的合法块（内容寻址无害，
  未来版本加 GC）。

**预计耗时**：约 5 小时（累计约 6.5 小时 / 60 小时）。

## 2026-11-30 阶段 2：增量算法

**已完成**：

- `codec` 模块：Zstd 封装（含未知大小流式解压）、稀疏游程编码（gap 合并、
  越界/截断检测）。
- `delta` 模块：XOR 差分 + 四候选（full / xor+zstd / xor+sparse /
  xor+sparse+zstd）自适应决策，min_gain=2% 增益门槛，编码耗时统计，
  force_strategy 实验开关。
- Manifest v2：块级三态记录（Full/Ref/Delta，84B 统一记录），delta segment
  计数器，XXH64 body 校验；v1 明确拒绝。
- Engine v2：
  - **先决策后写入**：Ref（probe：哈希命中+全字节比较）→ Delta（自适应）→
    Full，只有最终表示需要的字节落盘。v1 的"先写后决策"空间浪费已修正。
  - 增量链解析恢复：递归解析 + 每层 base 哈希验证 + 最终 content 哈希校验；
    max_chain_depth（默认 10）rebase 有界化恢复成本。
  - BlockStore 打开改为头扫描（O(元数据)），损坏在读取时校验暴露。
- 测试：8 套 198 项断言全部通过。新增 test_codec（14）、test_delta（15）、
  test_delta_engine（54，覆盖任务书 6 类必测场景：相同块/少量字节变/少量
  浮点变/大量浮点变/随机数据/12 版本长链 + 跨重开差分 + delta 载荷损坏 +
  reshape 回退）。
- demo_delta：4 版本（1 字节修复→sparse、5% SGD 更新→zstd、全量重随机→
  zstd 弱增益），全部逐字节验证。
- bench_delta：六模式（full/dedup/zstd/sparse/sparsezstd/adaptive）基准工具，
  每步恢复验证。
- docs/algorithms.md：算法设计与实证特性分析。

**阶段 2 中发现并修复的问题**：

1. BlockStore 嵌套目录 bug：delta store 在 /deltas/blocks 下创建段文件，
   破坏目录布局预期（测试捕获）→ 构造函数加 subdir 参数。
2. 基块为 Delta 表示时其原始字节不在 content store，下一版相同内容
   probe 不命中 → encode_delta 抛 A==B（强制策略基准触发）→ 增加显式
   base==B 检查，回退 Full。
3. 构造函数全量哈希校验导致：任何损坏都让 store 无法打开 + 打开开销
   O(全部数据) → 改为头扫描，校验移至读取时。

**实证研究观察（写入 algorithms.md §4.2）**：有界区间浮点重随机化后 XOR
并非纯随机（指数/符号位相关），zstd 仍压缩 ~8%——差分对"完全无关数据"
的价值接近零但非零，min_gain 门槛在此类场景保证安全回退。

**预计耗时**：约 8 小时（累计约 14.5 小时 / 60 小时，其中含权限故障等待时间
未计入）。

## 2026-11-30 阶段 3：异步写入

**已完成**：

- `async_writer`：生产者-消费者架构。训练线程 → **深拷贝暂存**（memcpy 后
  立即返回，训练线程可继续修改张量）→ **有界队列**（默认深度 2，即双缓冲：
  一个任务在写、下一个在暂存；满则阻塞背压，支持超时）→ 后台 Worker 执行
  完整 save（决策 + 写入 + fsync + 原子 Manifest 提交）→ `await()` 返回即
  **持久化确认**（manifest rename + 目录 fsync 完成才算 durable）。
- 语义区分：`stage()` 返回 = 提交暂存完成（训练线程延迟）；
  `await()` 返回 = 真正持久化完成。持久化延迟不以提交延迟冒充。
- 错误传播：worker 捕获 save 异常，`await` 抛出给调用方。
- Engine 加状态锁：save（worker 线程）与 restore/list（训练线程）并发安全。
- 崩溃恢复测试：fork 子进程 stage 大 checkpoint 后 `kill`（未 await），
  父进程重开存储，验证 manifest 只含已提交版本且可完整恢复。
- io_uring：按任务书"先保证 POSIX 可靠"原则，阶段 3 采用 POSIX
  （open/pwrite/fsync/rename），io_uring 留作后续可选优化（内核 5.15 支持）。
- 测试：test_async 23 项断言通过（往返、多版本并发、错误传播、崩溃恢复、
  drain）。全套 9 套 221 项断言。
- bench_async：sync / async / pipeline 三模式，分别统计训练线程延迟与
  持久化延迟，每步逐字节验证。

**阶段 3 中发现并修复的问题（并发调试记录）**：

1. **丢失唤醒死锁**：worker 在不持锁状态下写任务状态并 notify，
   awaiter 在锁内检查谓词 → 通知落在等待队列建立前被吞掉 → pipeline 模式
   永久阻塞。修复：状态写入与 notify 均置于互斥锁内。
2. **wait_until(max) 忙等隐患**：`stage()` 无限等待用
   `wait_until(time_point::max())`，内部超时换算可能溢出退化为主线程
   100% CPU 空转（压测 ~1/6 频率复现）。修复：无限等待改用带谓词的
   `wait()`。
3. **zstd 流式解压无进度防护**：输入耗尽但帧未完整（截断/损坏 payload）
   时 decompressStream 可无限空转。修复：无进度即报错。
4. 压测方法：timeout 循环压测 + stderr 进度标记定位卡点（stdout 全缓冲
   曾掩盖进度）。

**预计耗时**：约 6 小时（累计约 20.5 小时 / 60 小时）。

## 2026-11-30 阶段 4：PyTorch 集成

- C ABI 共享库（libtensordelta.so）：引擎打开/关闭、零拷贝张量指针数组保存、
  恢复到调用方缓冲、按名/按 id 查询、thread-local 错误、TSV 张量线格式。
- Python SDK：Store（支持 nn.Module / torch 字典 / numpy 字典）、
  torch_adapter（设备/精度往返，含 bfloat16 的 uint16 视角方案）、
  checkpoint 多版本助手。
- tests/test_basic.py、test_integrity.py 通过；python/examples/pytorch_demo.py：
  真实训练 5 步、3 个 checkpoint、恢复初始版本逐参数逐字节一致。
- 修复：0 维张量（BN 的 num_batches_tracked）保存规约 (1,) 与模型 shape ()
  的比较 → 元素数一致时重塑回模型形状。
- 预计耗时：约 4 小时（累计约 24.5 小时 / 60 小时）。

## 2026-11-30 阶段 5：性能实验

- scripts/run_experiments.sh：机器状态记录（meta.txt）+ /usr/bin/time -v
  CPU/内存指标 + 全部 CSV 落盘 results/；QUICK 冒烟模式。
- 工作负载升级为真实化：均匀浮点初始化 + SGD 式噪声漂移（±0.002）。
- 实验数据（详见 docs/experiments.md，全部逐字节校验 OK）：
  - 实验 1+2：10 版本 1340 MiB 逻辑 → 全量 10.9%、自适应 10.6%（最优），
    强制 Sparse 无收益验证了自适应必要性；保存 CPU ~2.3× 换 3.6% 增量写入。
  - 实验 3：连续对齐更新下块大小不影响空间；4 MiB 块恢复延迟 +55%。
  - 实验 4：链深 1→10 恢复延迟 33→75 ms，近似线性，rebase 机制必要。
  - 实验 5：异步使训练线程延迟 243.9→57.5 ms（4.2×），持久化语义不变；
    流水线受背压限速（诚实记录）。
  - 实验 6：真实 PyTorch 17M 参数模型 × 11 checkpoint，磁盘 71.1%，
    全部逐字节验证；保存 ~7.2 s/版本（稀疏编码 CPU 成本，如实记录）。
  - 整包 zstd 对照实测：92.21%（8% 收益），远逊去重+差分。
- 修复：bench_async pipeline 验证比较了被后续步骤覆盖的 bias 缓冲
  （基准 bug），改为快照比较；matplotlib 安装（清华镜像）。
- 预计耗时：约 4 小时（累计约 28.5 小时 / 60 小时）。

## 2026-11-30 阶段 6：竞赛交付

- docs/architecture.md（分层架构图 + 关键设计决策表）、docs/experiments.md
  （实验分析）、results/figures/（5 张实验图）、README 终稿、
  docs/presentation_outline.md（答辩 PPT 提纲）。
- 全部代码提交至 main/dev 分支。
- 预计耗时：约 3 小时（累计约 31.5 小时 / 60 小时）。

## 2026-11-30 优化轮（应团队要求：A1+A2+A3+C1）

**性能优化（全部经差分/回归测试验证）：**

1. **SSE2 向量化稀疏扫描**（codec.cpp）：pcmpeqb+movemask 精确 16 字节扫描。
   过程中发现并修复两个语义 bug（非零尾部覆盖缺失、合并循环 i 停位错误
   导致吞并长零区）——靠"原字节循环实现作为参照 + 50 组随机密度差分
   模糊测试"逐一对齐（65 项断言）。教训：向量化重写必须配差分测试。
   （中间的 SWAR haszero64 版本因跨 lane 借位不精确被放弃。）
2. **XOR 词级向量化 + 无收益候选跳过**：encode_delta 16.6→12.6 ms/MiB。
3. **xor+wordvarint 第 5 编码候选**（借鉴 FPC/FCBench 文献路线）：连续字 XOR +
   varint。低幅值字间差异数据有效（测试验证）；真实 SGD 负载上 zstd
   仍占优（71.1% 不变）——诚实记录，决策框架按数据自动落选。
4. **delta 写入批量化**：每 checkpoint 一次 put+fsync（原每块一次，
   65 次 fsync/checkpoint）。真实 torch 负载保存 **7.2s → 1.5-2.4s（~4×）**。
5. **基块缓存**：(tensor,bidx)→基块字节，content_id 校验防陈旧，
   预算有界（默认 1 GiB）。消除重复增量链解析。
6. 差分策略保存开销相对去重：2.3× → 1.2×。

**文档：**

- docs/related_work.md：与 CheckFreq (FAST'21)、Check-N-Run (NSDI'22)、
  LowDiff (HPDC'25)、FCBench (VLDB'24) 等的对比（含能力矩阵）。
- docs/experiments.md 更新为优化轮数据（全部重跑、全部逐字节校验）。
- results/figures/ 图表重新生成。
- presentation_outline.md 增加相关工作页（P10）与优化历程页（P11）。

**测试：** 全部 9 套 C++（232 项）+ 3 套 Python 通过；bench_torch 11 版本
逐字节验证。

**预计耗时**：约 5 小时（累计约 36.5 小时 / 60 小时）。

## 2026-11-30 评审响应轮（基线修正 + Workload-Aware 方向）

外部评审指出四项短板与一个基线定义错误，逐项响应：

1. **基线修正（评审"问题二"，真 bug）**：旧 `full` 模式实际含去重
   （与 dedup 结果完全相同），缺真·全量重写基线。新增 `fullcopy`
   模式（绕过去重索引、允许重复内容）+ PutStats 返回位置。
   修正后分层归因：**fullcopy 1280.7 MiB → 去重 146.6（-88.6%）
   → 自适应 141.4（-89.0%）**——89.4% 来自去重，差分再省 3.6%，
   不再把 10.6% 归功差分。
2. **特征预测 + 联合代价决策（创新 B+C）**：DeltaParams 增加
   predict（~3% 采样估计非零率，先门控候选再编码）与联合权重
   `J = size + w_r·restore + w_c·cpu`（默认纯大小=原行为）。
   微基准：稠密差分编码 13.7→10.9 ms（-21%），选择结果与穷举一致；
   cpu_weight 可使决策回退 Full（测试验证）。
3. **规模与更新模式矩阵（创新 A 的分析版）**：bench_workload，
   权重 + Adam 优化器状态，4 种更新模式 × 100MiB/1GiB/4GiB（12GiB
   逻辑量），全部逐字节校验。**核心发现：优化器状态是压缩难点**
   （tiny 模式仅压到 77-79%），支持 Workload-Aware 方向。
4. **多阶段崩溃注入**：rename 前/rename 后 fsync 前/反复崩溃 ×3
   三个场景测试通过；诚实声明进程崩溃 ≠ 断电。
5. **孤儿块 GC**：按 Manifest 引用位置回收无引用段文件 + 清理
   manifest.bin.tmp；测试验证崩溃遗留被回收。限制：段内块级
   compaction 留作 future work。
6. **持续训练端到端实验**（响应"短板 2"）：100 迭代每 10 步保存，
   流水线端到端 -14%（vs 单次提交等待 4.3×）——两个数字区分表述。
7. 全部实验重跑 + 图表重生成；experiments.md 全面重写（含基线定义
   说明与分层归因表）。

**预计耗时**：约 6 小时（累计约 42.5 小时 / 60 小时）。

## 2026-11-30 第四轮：并行编码性能与实验同步（独立分支 feature/parallel-encode-review）

按评审工作书执行（完成本轮后停止，等待人工审查）：

1. **任务一（内存复制审计）**：发现基块数据在缓存命中路径被拷贝三次
   （cache→base_bytes→EncodeTask::base），稠密负载峰值 ≈ 模型大小。
   提出不可变共享基块缓冲方案（shared_ptr 发布），**待人工审查后实施**。
2. **任务二（线程扩展性）**：1/2/4/8/16 线程 × 3 次重复 × 3 GiB 负载，
   15/15 逐字节校验 OK。编码墙钟 9.8× 扩展；端到端 1.72×（Amdahl：
   串行 fsync ~25 s 是天花板，实测与预测吻合）。累计 CPU 随线程 +57%。
   详见 docs/parallel_encoding_benchmark.md。
3. **任务三（瓶颈归因）**：阶段分解确认编码不再是主要瓶颈（并行后
   ~17%），批量写+fsync（~24 s）成为主导。写并行化/流水线化收益预期
   有限（分析见 parallel_encoding_review.md §二），不做；持久线程池
   不做（无证据）。
4. **任务四（文档）**：四份主文档更新（并行编码架构、线程对照表、
   墙钟/累计 CPU 区分、峰值 RSS 10–13 GiB、新瓶颈）。
5. **任务五（正确性）**：全部测试通过；新增跨线程数一致性测试
   （1 vs 8 线程存储足迹与恢复字节完全一致，18 项断言）；
   **ThreadSanitizer 0 数据竞争告警**（GCC 9 libtsan 缺 preinit 对象，
   采用分离编译 + 手工链接 libtsan 绕过）。

**预计耗时**：约 5 小时（累计约 50 小时 / 60 小时）。

## 2026-11-30 第五轮：异步写入内存累积修复（响应第三轮源码审查）

**P0（源码级真问题，此前未修复）：**

1. `all_` 注册表 + `job->buffers` 永不释放 → 长期运行的 writer 内存
   随 checkpoint 数量线性累积。修复：重构为无中央注册表设计——
   Handle 自带 shared_ptr，job 终态即 `release_memory()` 释放载荷；
   `drain()`/`in_flight()` 改用 `outstanding_` 计数（O(1)，消除
   worker 每完成一任务的 O(历史任务) 扫描）。
2. `stage()` 容量预留前置：先占槽再深拷贝（原实现先拷贝后等容量，
   多生产者阻塞时各自持有整份 checkpoint 内存，无界）。
   现在分阶段内存严格 ≤ queue_depth × checkpoint 大小。

**P1：**

1. README 测试清单/命令与实际同步（11 套 342 项，补 crash_inject 与
   thread_consistency 两个二进制）。
2. parallel_encoding_benchmark.md 单位错误修正（"1 GiB 块"→"1 MiB 块"）。

**测试：** 全部 11 套 C++（342 项）+ 3 套 Python 通过。

**预计耗时**：约 2 小时（累计约 52 小时 / 60 小时）。

## 2026-11-30 第五轮 5.1：长期运行内存稳定性验收（1000+ checkpoint）

- 新增 td_test_longrun_memory（queue_depth 1/2/4 × 1000 checkpoint ×
  4 MiB，确定性内容重放验证，/proc 采样 RSS/VmHWM，CSV + 曲线图）。
- 过程中修复测量口径 bug（/proc 前缀比较 7 字符 vs 6 字符导致读数
  恒为 -1，验收曾虚假通过——修正后重测）与 copyfail 场景 checkpoint
  计数断言。
- **真实验收数据**：RSS 斜率 0.04–1.30 KB/checkpoint（泄漏特征
  4096 KB/checkpoint），`outstanding_` ≤ depth 恒成立，3000 个版本
  全部逐字节恢复；失败任务与拷贝失败路径均正确释放内存与容量槽。
- **ThreadSanitizer 0 竞争**；全部 11 套测试 + 3 套 Python 通过。
- 曲线图：results/figures/longrun_memory.png。

**预计耗时**：约 2 小时（累计约 52.5 小时 / 60 小时）。

## 2026-11-30 第五轮 5.2：共享基块缓冲（经批准实施第四轮任务一方案）

- base_cache_ 改存不可变 shared_ptr<const vector>；EncodeTask 零拷贝引用；
  缓存缺失路径 resolve 后单次发布，任务与缓存共享同一份。
- 实测（3 GiB 负载 / 8 编码线程）：峰值 RSS 11.58 → 9.69 GiB（-1.9 GiB）；
  保存延迟与正确性无回退（342 项断言 + 逐字节校验）。
- 另：stage() 快照语义已文档化（并发修改边界条件，见 async_writer.hpp）。

**预计耗时**：约 1.5 小时（累计约 54 小时 / 60 小时）。

## 2026-12-01 v2 实验轮（PR #5 合并后）

1. 拉取合并 main（v2 polish + 耐久性修复，3635d31）；全量构建 + 12 套
   C++（15,731 项断言）+ Python 全绿。
2. 完整实验套件重跑（含 shufflezstd）：策略空间下界 141.4→139.4 MiB；
   adaptivep 保存 258ms 首次低于仅去重；链深 10 恢复 62→42.7ms（并行恢复）；
   torch 保存 2.0-2.5s→0.6-0.8s、空间 71.1%→65.0%。
3. **修复 v2 真实 bug**（bench_llm_4090 逐字节校验发现）：0 维张量
   （AdamW step 标量）恢复后形状 ()→(1,)——np.ascontiguousarray 的
   ndim≥1 提升 + 空元组 falsy-or 陷阱 + 加载路径同类问题，三处修复 +
   回归测试（97875c5）。
4. **4090 LLM 基准**（110M BF16，7 基线，全逐字节一致）：全参微调
   53.9%（vs zstd 67.4%）且保存/恢复更快；LoRA 17.7% + 保存 6.1×。
   safetensors 恢复最快（100ms）但零压缩——如实并列报告。
   异步背压边界诚实记录（持久化 > 保存间隔时训练阻塞高于同步）。

**预计耗时**：约 5 小时（累计约 59 小时 / 60 小时）。

## 2026-12-01 第六轮：array-like 回归修复 + 文档数据校准（响应外部评审）

1. **修复 0 维修复引入的回归**：普通列表（无 .shape 的 array-like）被
   记录为形状 ()，保存报 "payload != shape/dtype size"。改为先
   np.asarray 取真实形状再转连续缓冲（显式 shapes 覆盖仍优先）；
   列表/嵌套列表/0 维回归测试全部通过。
2. **LoRA 表述校准**：README/报告改为"v2 同步 17.7%，平均保存
   2467→474 ms（5.2×）"；仅去重 18.2%/296 ms（8.3×）单独列出；
   删除混用模式的"6.1×"。LoRA 表补 XOR+Zstd（无洗牌）行。
3. **异步标签校准**：LLM 基准的异步数字是"训练线程阻塞"（提交+等待
   前一任务之和），非持久化时延——重标并注明口径限制（准确持久化
   时延需逐任务时间戳，future work）；改为报告有依据的对比：
   训练阻塞比同步 full +13.0% / LoRA +68.6%。
4. **safetensors 边界**：恢复计时只含文件加载+CPU 张量校验，已注明
   口径差异；LLM 基准校验范围改为"末次 checkpoint 逐张量 torch.equal"
   （全版本逐字节校验由 C++ 套件覆盖）。
5. **表格-CSV 同步**：实验 1+2（去重 268.7/自适应 296.4/预测门控
   258.4 ms，补 Shuffle+Zstd 行 139.4 MiB）、实验 4（28.5–42.7 ms）、
   实验 5（280.95/58.14/345.59 ms；持续 7882→6818 ms，-13.5%）、
   README（torch 65.0%、链深、异步行）全部对齐当前 CSV。

**预计耗时**：约 1.5 小时（累计约 60.5 小时 / 60 小时，略超支）。

## 2026-12-01 第六轮补充：实验 3/6 旧数据、链深归因、safetensors 表述

1. 实验 3（块大小）与实验 6（torch 负载）同步至当前结果。4 MiB 块在
   本次测量中的恢复均值为 128 ms。ConvNet 逻辑总量 714.4 MiB，存储占
   65.0%，后续十次保存均值 0.688 s，实测范围 0.611–0.831 s。
2. 链深 28.5–42.7 ms 来自 `bench_delta` 的默认单线程恢复配置。
   两次测量间有多处实现改动，缺少逐项性能对照。
3. safetensors 100 ms 不再称"恢复最快"：口径仅覆盖文件加载+CPU 张量
   校验，与其他模式不可直接比较，如实标注。

**预计耗时**：约 0.5 小时（累计约 61 小时）。

## 2026-12-01 第七轮：EINTR 数据完整性修复 + 文档统一（响应外部评审）

**P0（存储可靠性）**：
- `read_exact()` 的 `r <= 0` 把 {EOF, EINTR, 真实 IO 错误} 混为"残尾"，
  信号中断或磁盘错误都可能触发对有效数据的 ftruncate。修复：EINTR
  重试；真实 IO 错误 throw（绝不截断）；仅干净 EOF/短读视为残尾。
  （`write_exact` 队友在 v2 已修过 EINTR，本次补齐读路径。）
- 新增 td_test_eintr：SIGALRM（无 SA_RESTART）+ 30μs 定时器轰击下
  60 次 reopen + 双版本恢复，实测 **23,767 次信号中断**全部存活
  （183 项断言）。测试同时报告中断计数（覆盖透明）。

**文档统一（5 处）**：
- README 合成负载 141.4→139.4 MiB（-89.1%）；测试口径 13 套/13,914 项
  （补 longrun_memory、eintr 两个目标）。
- related_work.md：LowDiff 会议 HPDC'25 → **SC'25**（经 ACM DL/SC25
  议程/DBLP 查证）。
- presentation_outline.md：71.1% → 65.0%。
- bench_llm_4090.py 头注：torch.equal 如实描述为"末次 checkpoint 逐
  张量值/形状校验"（全版本字节级扫描在 C++ 套件）。
- parallel_encoding_review.md：共享缓冲"待审查"旧表述更新为已实施。

**预计耗时**：约 1.5 小时（累计约 62.5 小时）。

## 2026-12-01 GPT-2 Small 8 卡 DDP 实验（外部实验方案）

按固定配置方案实施：新增 benchmarks/bench_gpt2_small_ddp.py（prepare/
train/replay/resume/compare/fixture 六入口），GPT-2@607a30d + wikitext-2
@b08601e 固定 revision，8 rank NCCL DDP、BF16 autocast、种子 17、
12 update、4/8/12 步存、第 8 步真实重启。

**结果**（详见实验 11）：
- 双模式参考轨迹完成（全参 NLL 3.7285→3.5018；LoRA→3.7084；LoRA 装配
  校验 0.59M/24 层精确命中）。
- 双后端回放：全参 TD 74.8%、LoRA **26.2%**（后续版保存 6.6×），
  逐字节校验全过。
- 两次真实 8 卡重启：恢复点逐字节精确（digest+next_seqs 断言），
  序列/LR 逐步一致；loss 漂移 0.27–0.33——**严格续训等价未成立**，
  归因 dropout-RNG 跨进程捕获不充分（参考轨迹跨进程确定性已验证，
  权重/批次/LR 已排除），按方案要求如实报告。
- 故障注入：crash 前 rename 子进程 137 退出，重开完好（ext4 挂载）。

**开发中排障记录**：旧 py3.8 torchrun 混用（换 python3 -m
torch.distributed.run）、TCPStore 集合点不可回连（127.0.0.1 静态）、
标签 int32（.long()）、保存双重包装与 rank 竞写（rank0 单写者）、
NCCL 无 CPU 后端（gloo 组）、对象广播就地语义（列表读回）。

**预计耗时**：约 4 小时（累计约 66.5 小时 / 60 小时，超支来自六轮评审
响应与本实验）。

## 2026-12-02 GPT-2 实验评审响应：两个真 bug 修复，续训等价达成

外部评审指出三个 P0，全部属实并修复：
1. **优化器状态静默丢弃**（真 bug）：load_state_dict 用活动 param_groups
   （Parameter 对象）配 int 键状态，id_map 全失配 → AdamW 矩丢失。
   修复：以当前 state_dict 为模板；新增逐参数矩位级断言
   （assert_optimizer_state_restored）。
2. **验证口径**：np.array_equal → 位级 byte_equal（dtype/shape/tobytes，
   区分 ±0.0）；replay/resume 增加 state_digest 双向断言。
3. **compare 误报 PASS**：增加 loss 判据、最终模型+优化器状态位级比对、
   三级判定（STRICT bitwise / EQUIVALENT(≤1 ULP) / FAIL）。

**排障中独立定位第三个真 bug**：from_pretrained 默认 eval 模式且 resume
未调用 model.train() → 续训无 dropout、loss 系统性偏低（确定性双运行
差分定位：两次重启 loss 逐位复现 3.6566 → 模式错误而非数值噪声）。

**最终结果**：LoRA **STRICT bitwise PASS**（loss/权重/优化器全逐位 +
digest）；全参 loss 逐位一致、最终状态 ≤1 ULP（110160/411.9M 元素，
NCCL allreduce 顺序差异，BF16 前向吸收）。LoRA adapter-only 回放基线：
3 版共 19.2 MB。RNG 捕获本就正确的结论以 dropout 掩码逐位一致为证。

**预计耗时**：约 3 小时（累计约 69.5 小时）。
