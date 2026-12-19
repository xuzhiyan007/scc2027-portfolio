# HPC 与 CUDA 性能工程作品集

xuzhiyan · MPI / OpenMP · CUDA · 性能测量与数值验证

四个项目来自 SCC 2027 校内选拔，涵盖 CUDA 推理优化、稀疏计算和 MPI 性能分析。每个项目都附有实验报告、代码和测量记录。

| 想看什么 | 从这里开始 |
| --- | --- |
| CUDA 算子怎么改，叠加量化后效果如何？ | [YALM Prefill 优化](projects/yalm/README.md#prefill-optimization) · [YALM Decode 优化](projects/yalm/README.md#decode-optimization) |
| 为什么增加 MPI 进程后，迭代反而变慢？ | [HPCG 扩展曲线和实验分析](projects/hpcg/README.md#结果) |

## 代表项目

### YALM · Qwen2.5 CUDA 推理优化

在 RTX 4060 Laptop GPU 上适配 Qwen2.5-1.5B，按 Prefill 和 Decode 分别定位开销，实施多行投影、共享 K 和分片 attention。**最终方案在上述优化基础上叠加 FFN INT8 权重量化**。合入后以同轮优化 FP16 为对照，在输出 64 token 的测试中，后续每 token 延迟降低 **30.4%–33.5%**，首 token 延迟增加 **24.4%–28.3%**，模型文件从 **3.089 GB 降至 1.935 GB**。延迟复测数据来自实验报告。

[Prefill 优化表](projects/yalm/README.md#prefill-优化表) · [Decode 优化表](projects/yalm/README.md#decode-优化表) · [最终 INT8 对照](projects/yalm/README.md#最终方案-ffn-int8) · [CUDA 量化内核](projects/yalm/code/quant_ffn.cu)

### HPCG · MPI 扩展性与稀疏计算诊断

固定全局网格和每进程 1 个 OpenMP 线程，将 MPI 进程数从 16 增至 32 后，每次迭代耗时中位数由 **411.19 ms 升至 695.17 ms**。我结合多重网格阶段计时和 rank 事件追踪分析等待，并通过前后对照比较紧凑 CSR 布局。另一次提交长测取得 **8.13633 GFLOP/s**，计时 **2022.53 s**，结果为 `VALID`。

[实验报告](projects/hpcg/README.md) · [扩展曲线](projects/hpcg/evidence/strong-scaling.png) · [rank 事件采集代码](projects/hpcg/code/TraceEvents.cpp) · [长测日志](projects/hpcg/evidence/submitted-long-run.txt)

## 其他项目

| 项目 | 我的工作 | 代表性结果 |
| --- | --- | --- |
| [HemePure · MPI、监控与 SIMD](projects/hemepure/README.md) | 固定 UnevenArms 输入，比较进程数、监控开关和 SIMD 编译选项 | 同一云实例上从 1 增至 4 rank，仿真耗时中位数由 **82.1 s 降至 26.1 s**，加速 **3.146×** |
| [OpenFOAM · MPI profiling](projects/openfoam/README.md) | 源码构建 v2412，为 motorBike 构建 mpiP 计数验证和重复测量流程 | `MPI_Waitall` 累计时间中位数居首，**33.781 s**。`MPI_Isend`、`MPI_Irecv` 各 **1,655,048 次**，并列调用最多 |

[选拔任务与交付物索引](docs/tasks.md) · [简历项目条目](docs/resume.md) · [源码与数据出处](docs/sources.md)

## 在本机复核结果

```bash
python tools/check_evidence.py
```

Python 3.10+，仅使用标准库。脚本读取 HPCG 基准日志、HemePure 原始报告和 OpenFOAM mpiP 文件，复核代表性结果。YALM 部分可重算 Decode V2 的机器汇总，并核对 INT8 报告转录表的数值一致性。

## English overview

Four performance-engineering projects from an SCC 2027 campus selection. The main case studies are CUDA inference on an RTX 4060 Laptop GPU and HPCG profiling with MPI/OpenMP. Each project links to experiment code and measurement evidence. The reports are written in Chinese.
