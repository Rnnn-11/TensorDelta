# TensorDelta 环境报告（阶段 0）

检查时间：2026-11-30
检查方式：只读命令，未修改任何系统配置或已有文件

---

## 1. 操作系统与硬件

| 项目 | 结果 | 评估 |
|---|---|---|
| 操作系统 | Ubuntu 20.04.1 LTS (Focal Fossa) | ✅ 满足要求 |
| 内核 | 5.15.0-139-generic | ✅ 支持 io_uring（可选后端可用） |
| CPU | AMD EPYC 7313 16-Core，64 逻辑核 | ✅ 充足 |
| 内存 | 503 GiB 总量，303 GiB 可用 | ✅ 充足。注意：系统 Swap 已用 56/59 GiB，说明服务器上有其他负载在占用内存，实验时需避免大内存分配 |
| GPU | 8 × NVIDIA GeForce RTX 4090（24 GB each），CUDA 可用 | ✅ 可用于生成真实 PyTorch Checkpoint（非必需依赖） |
| 文件系统 | /data5 为 ext4 | ✅ 满足要求 |

## 2. 磁盘空间

| 挂载点 | 文件系统 | 容量 | 可用 | 使用率 | 说明 |
|---|---|---|---|---|---|
| /data5 | ext4 | 13T | 2.9T | 76% | ✅ 项目将放在这里 |
| /（根分区） | ext4 | 817G | **7.7G** | **100%** | ⚠️ 根分区几乎满，**所有项目数据、构建产物、实验数据必须放在 /data5**，禁止写入根分区 |

## 3. 工具链

| 工具 | 版本 | 评估 |
|---|---|---|
| GCC / G++ | 9.4.0 | ✅ 完整支持 C++17；C++20 仅部分支持 → **项目采用 C++17** |
| CMake | 3.20.0（位于 `/usr/local/bin/cmake`） | ⚠️ 见下方"已发现问题" |
| Git | 2.25.1 | ✅ 可用 |
| Python | 3.14.7（`/public_datasets/hqy/miniconda3-new/bin/python3`） | ✅ 可用，但注意这是共享的他人 miniconda 环境（见"已发现问题"） |
| PyTorch | 2.9.0+cu126，CUDA 可用（8 卡） | ✅ 可生成真实模型 Checkpoint |
| NumPy | 2.5.4 | ✅ 可用 |

## 4. 依赖库

| 依赖 | 状态 | 评估 |
|---|---|---|
| Zstd | 系统库 1.4.4（头文件 `/usr/include/zstd.h` + `libzstd.so`/`.a` 齐全）；CLI v1.5.7；conda 环境内另有 libzstd 1.5.7 | ✅ 直接使用系统库链接即可 |
| XXHash | **未安装**：无头文件、无库、无 pkg-config 记录 | ❌ 缺失，见下方安装方案 |

## 5. 已发现的问题

### 问题 1：用户 PATH 中的 cmake 是损坏的 pip 脚本
`~/.local/bin/cmake` 是 pip 安装的 wrapper，其解释器指向已不存在的 conda 环境
（`/data3/ipad_3d/miniconda3/envs/flux/bin/python3.10`），直接运行 `cmake` 报 "bad interpreter"。
系统真正可用的是 `/usr/local/bin/cmake`（3.20.0）。
**处理**：不修改用户的 PATH/文件，构建命令中显式使用 `/usr/local/bin/cmake`。

### 问题 2：Python 来自共享的他人 conda 环境
当前 `python3` 解析到 `/public_datasets/hqy/miniconda3-new/bin/python3`，属于另一位用户
（hqy）的公共数据集目录下的环境，未来可能变动。Torch 2.9.0 目前可用。
**处理**：可接受，用于生成测试数据的脚本仅依赖 torch/numpy；若后续环境变动再议，不在本项目内安装新 Python 环境。

### 问题 3：XXHash 缺失
**最小化安装方案（二选一，推荐 A）**：
- **方案 A（推荐）：源码 vendoring**。把 xxHash 的单头文件实现（`xxhash.h`，约 6k 行，官方 single-header 发行版）放入 `cpp/third_party/xxhash/`，随项目 Git 管理。零系统改动、零 sudo、可复现、便于答辩时说明依赖。项目内以 `-DXXH_INLINE_ALL` 或直接编译使用。
- **方案 B**：`sudo apt install libxxhash-dev`（Ubuntu 20.04 提供 0.8.0）。需要 sudo 权限，且依赖系统状态。

### 问题 4：存在一个拼写有误的空目录
`/data5/ddong/tensoedelta/`（注意拼写为 tensoedelta，少一个 r）已存在且为空（创建于今日 12:34）。
**处理**：未删除（遵守不删文件原则）。项目实际目录将采用 `/data5/ddong/TensorDelta/`，
该空目录请你确认后自行删除或保留。

## 6. 项目目录现状

- 任务书中提到的 `/ddong/TensorDelta` 不存在（服务器上无 `/ddong` 路径）。
- 实际工作区为 `/data5/ddong/`，已有其他项目 `streamrenderh3/`。
- **建议项目根目录：`/data5/ddong/TensorDelta/`**（本报告已写入该目录）。

## 7. 服务器适用性结论

**适合开发。** 理由：
1. GCC 9.4 + CMake 3.20 + 系统 Zstd 头文件/库齐全，C++17 项目可立即编译；
2. /data5 有 2.9T 可用空间，ext4 文件系统满足实验要求；
3. 64 核 CPU + 503G 内存足以完成全部性能实验；
4. 8 × RTX 4090 + PyTorch 2.9 可生成真实训练 Checkpoint（可选增强项）；
5. 内核 5.15 支持可选 io_uring 后端（阶段 3）。

需注意的限制：
- 根分区已满 → 一切数据放 /data5；
- 服务器为多人共享（Swap 高占用、他人 conda 环境）→ 性能实验应记录同时段负载，测试前检查 `free`/`uptime`，避免把他人负载导致的抖动误判为自身实验结果；
- 使用 C++17 而非 C++20。

## 8. 阶段 0 依赖安装结论

唯一缺失依赖为 XXHash。推荐方案 A（vendoring，无需任何系统改动），待用户确认。
