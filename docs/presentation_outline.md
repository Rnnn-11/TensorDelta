# TensorDelta 答辩 PPT 内容提纲

建议 10–12 页 / 10 分钟。

## P1 封面
TensorDelta —— 面向大模型训练的张量感知无损增量 Checkpoint 存储引擎
团队信息 · 赛题：Massive Storage 自由赛

## P2 问题：大模型训练的 Checkpoint 之痛
- 每个 checkpoint = 全量参数副本：1B 参数模型 fp32 ≈ 4 GiB/份
- 每 N 步保存一次 → 存储爆炸；保存期间训练停顿
- 传统方案：整包压缩（浮点参数压缩率低，实测 zstd 仅省 ~8%）、文件级去重（粒度太粗）

## P3 核心思路（一页讲清）
张量 → 块 → 三种表示：**Ref（去重）/ Delta（自适应 XOR 差分）/ Full**
+ 异步持久化（训练线程只做 memcpy）
一句话：相同内容零成本，相似内容差分化，自适应保证差分永不做亏本买卖

## P4 创新点一：Tensor 感知的细粒度去重
- 块级内容寻址（XXH3-128）+ 全字节比较确认（不赌哈希碰撞概率）
- 跨张量/跨版本全局去重
- 数据：合成负载 10 版本 1340 MiB → 10.9%（去重单独）；真实负载分析

## P5 创新点二：自适应无损增量编码（核心创新）
- 每变更块 4 候选：full / xor+zstd / xor+sparse / xor+sparse+zstd
- 实际编码大小竞争 + 2% 增益门槛 + 链深上限 rebase
- 关键研究发现：浮点小漂移的 XOR ≠ 稀疏（尾数密集、指数零散），
  zstd 占优；强制 Sparse 与全量重写空间持平（实验实测）——
  这就是为什么需要自适应
- 数据：空间达到单策略最优下界，保存延迟反而最低（跳过无效尝试）

## P6 创新点三：面向训练的异步持久化
- stage（memcpy）→ 有界双缓冲队列 → 后台 fsync + 原子 Manifest 提交
- 提交 ≠ 持久化：await 语义 = fsync+rename 完成；崩溃一致性测试（kill -9）
- 数据：训练线程延迟 243.9 → 57.5 ms（4.2×），持久化语义不降级

## P7 系统架构
分层图（python → C++ 引擎 → POSIX 存储层 → benchmark）+ 保存/恢复/异步
三条路径示意（见 docs/architecture.md）

## P8 数据正确性与可靠性
- 每块恢复后 content hash 校验 + 每层 base 验证；manifest XXH64 + 原子 rename
- 11 套 C++ 测试（342 项断言）+ 3 套 Python 测试，全绿
- 覆盖：段残尾截断、盘上损坏、manifest 损坏、哈希碰撞防御、
  6 类差分场景、崩溃恢复、错误传播
- 全部实验"恢复即验证"：每一个性能数字背后都有逐字节校验

## P9 实验结果总览（4 张图）
- 空间对比图（exp12_space.png）
- 链深-恢复延迟图（exp4_chain.png）
- 训练线程 vs 持久化延迟图（exp5_async.png）
- 真实 PyTorch：17M 参数 × 11 checkpoint → 65.0%（v2），全部逐字节一致

## P10 相关工作与差异化（docs/related_work.md）
- CheckFreq (FAST'21)：异步两阶段——我们同一思想的 CPU-only 轻量实现（4.2×）
- Check-N-Run (NSDI'22)：增量 + **有损量化**——我们严格无损 + 逐块 hash 验证
- LowDiff (HPDC'25)：差分 checkpointing 方向最近的论文——我们的差异：
  块级 5 候选自适应决策（文献多为固定格式）
- FPC/FCBench：无损浮点压缩 1.2–2×——我们实现的第 5 候选 xor+wordvarint
  借鉴此路线（简化预测编码，与经典 FPC 明确区分）
- 一句话：文献在规模和分布式上领先；我们在无损语义下的自适应机制组合

## P11 优化历程（工程能力的证明）
- 异步 fsync 批量化：真实 torch 负载保存 7.2s → 1.5-2.3s（~4×）
- 稀疏扫描 SSE2 向量化 + 差分模糊测试保证语义完全一致（65 项断言）
- 基块缓存（content_id 校验的暂存基块）消除重复链解析
- XOR 词级向量化 + 无收益候选跳过
- 所有优化前后均有逐字节校验的对比实验

## P12 局限与诚实的代价
- 增量编码 CPU 成本仍高于全量（用 CPU 换磁盘，已从 2.3× 优化但非零）
- 连续对齐更新下块大小不敏感；散布更新才能体现小块优势
- 共享服务器背景负载 → 绝对延迟含噪声（横向对比同时段同负载）
- io_uring 未实现（POSIX 先行，接口已预留）
- 真实 SGD 负载上 xor+zstd 仍优于 xor+wordvarint（wordvarint 候选按数据特征自动落选，
  机制有效但该数据集上无增益——如实报告）

## P13 总结与展望
- 交付：可运行系统 + 可复现实验 + 342 项断言的测试体系
- 已完成：SIMD 稀疏扫描 / xor+wordvarint 第 5 候选 / fsync 批量化 / 基块缓存
- 展望：多目标决策（时间+空间）/ io_uring 后端 / 分布式多副本 /
  与 FSSpec/HuggingFace 生态集成 / 更大规模真实模型验证

## P14 演示
live demo：demo_delta（策略自适应）+ python/examples/pytorch_demo.py
（真实训练保存/恢复）+ 数据校验输出
