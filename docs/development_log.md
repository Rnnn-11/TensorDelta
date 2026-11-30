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
