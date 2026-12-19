# HemePure：UnevenArms 的 MPI 扩展性、监控和 SIMD

[作品集首页](../../README.md) · [源码](code/) · [原始报告与结果](evidence/)

## 实验设计

在同一 Ubuntu 22.04 云实例上运行 HemePure CPU 版（Xeon 6982P-C，客户机 4 核 / 8 vCPU），固定 UnevenArms 的 105,337 个格点与 10,000 步。各主要配置进行三次正式测量，以 `report.txt` 的 `Simulation total` 最大列为仿真耗时，按格点数 × 步数 ÷ 耗时计算整体 MLUPS。

## 结果

| MPI rank | 耗时中位数 / s | 整体 MLUPS | 相对 1 rank | 并行效率 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 82.1 | 12.830 | 1.000× | 100.00% |
| 2 | 75.9 | 13.878 | 1.082× | 54.08% |
| 4 | 26.1 | 40.359 | 3.146× | 78.64% |

![HemePure 扩展性](evidence/scaling.png)

4-rank 布局中 rank 0 的计算格点为 0，另外三 rank 分到 33,406、38,311、33,620 个格点。格点分配和计时一起解释 2 → 4 rank 的变化。这组实验在单节点执行。 [三次逐轮数据](evidence/scaling-measurements.csv)

固定 4 rank 的云端 monitoring 实验中，开启和关闭时的仿真中位耗时分别为 **26.7 s、23.5 s**，开启相对关闭增加约 **13.6%**。同平台 A（SSE3 与 AVX2 开关均开）、B（均关）、C（仅 SSE3）的开启监控中位数为 26.7、42.1、26.2 s。A 的显式代码路径优先选择 SSE3，因此在本机 WSL 中另测 D（仅 AVX2）。该批次 D 为 32.0 s、B 为 43.1 s，相对本机 B 加速 1.347×。 [云端对照](evidence/cloud-followups.csv) · [WSL 补测](evidence/wsl-simd-measurements.csv)

## 代码与复现

[扩展性 runner](code/run_task1_scaling.py)校验步数、监控状态和进程格点总数，再计算 MLUPS。[构建脚本](code/build_followups.sh)控制 intrinsic 开关，[后续实验](code/run_followups.py)控制监控和编译变体。历史云端脚本使用 `/opt/HemePure` 下的配套构建和算例。新机器先按锁定版本构建并按脚本内的路径准备几何、XML 和各版二进制。 [HemePure 上游版本](https://github.com/UCL-CCS/HemePure/tree/0bf67b16b23b41a06507810337a445f9916d62bf)
