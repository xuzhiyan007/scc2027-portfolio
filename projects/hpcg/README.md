# HPCG：配置筛选、MG 诊断与稀疏布局实验

[作品集首页](../../README.md) · [源码](code/) · [测量数据](evidence/)

## 系统配置与实验方法

Windows 11 + WSL2，Ubuntu 24.04，Intel Core i9-13900HX（8P+16E、32 个硬件线程），约 32 GiB 宿主内存，WSL 可见约 15.46 GiB。WSL 报告的是虚拟 CPU 拓扑，负载期间的物理频率没有可靠实测。使用 GCC 13.3 和 Open MPI 4.1.6，在相同全局网格下比较 MPI/OpenMP 组合并核对 HPCG 的四项数值检查。

HPCG 对多重网格预条件共轭梯度中的稀疏访存、归约与进程协作敏感。初始 4×2 长测中 MG 占计时约 84.8%。因此继续拆分各层的本地计算、Halo 相关操作和等待，并用 rank 时间线检查等待发生在发送开始前还是之后。`MPI` 内的等待同时受对端到达时间和通信进展影响。

## 结果

| 批次 | MPI × OpenMP | 全局网格 | 计时 / s | GFLOP/s |
| --- | --- | --- | ---: | ---: |
| 初始基线 | 4 × 2 | 256×256×128 | 602.552 | 6.33769 |
| 提交长测 | 16 × 1 | 256×256×128 | 2022.53 | 8.13633 |

两项均为 `VALID` 日志。运行批次不同，表中是历史观测，不用于隔离一个参数的独立收益。提交长测仍使用日志所示的参考计算内核，不能把其成绩归因于后续 CSR 或 CUDA 实验。 [基线原始输出](evidence/baseline.txt) · [提交长测原始输出](evidence/submitted-long-run.txt)

![固定全局规模的 MPI 扩展曲线](evidence/strong-scaling.png)

图中为独立的配置筛选批次，固定全局网格及每 rank 1 线程，每配置测量三次。 [配置筛选统计](evidence/mpi-openmp-study.json)

### 紧凑 CSR 前后对照

同样采用 8 rank × 1 线程、全局 192³。连续存储、紧凑 CSR、连续存储三次分别取得 **7.72396、8.73177、8.32523 GFLOP/s**，计时分别为 620.703、561.504、592.125 秒。相同控制版本在前后两次之间变化 7.78%，CSR 相对较快的后对照高 4.88%。CSR 与后对照计时均不足 600 秒，保留作调优观测。 [同批完整数据](evidence/layout-aba.json)

## 代码与复现

- [布局实验](code/Layout16Kernels.cpp)展示稀疏存储及内核组织，[实验内核](code/Opt16Kernels.cpp)和 [CUDA 探索](code/Opt16Gpu.cu)保留了其他候选实现。原始内核整合补丁已对实验所用的 `source-original` 快照通过 `git apply --check`，对应的是内核探索批次。 [补丁](code/experimental-kernels.patch) · [HPCG 上游许可证](code/LICENSE-upstream.txt)
- [rank 事件采集](code/TraceEvents.cpp)、[MPI 归约探针](code/allreduce_probe.c)和 [配置耗时模型](code/config_models.py)可用于阅读诊断方法。模型使用早期数据拟合，再比较留出的进程配置，32 rank 处出现的误差提示单一模型不足以解释扩展性。
- 复跑提交配置时需先获得配套 HPCG 3.1 并构建 MPI/OpenMP 版本。原日志记录 16 rank、每 rank 1 线程、进程网格 `4×2×2`、局部网格 `64×128×64`。运行后检查总计时和 `VALID`。实验内核依赖上游源码及集成配置。
