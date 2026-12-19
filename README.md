# SCC 2027 | HPC & CUDA Performance Portfolio

xuzhiyan · MPI / OpenMP · CUDA · 性能测量与数值验证

来自 SCC 2027 校内选拔的四个项目。我在这些项目中搭建对照实验，使用计时、MPI 事件或 CUDA profile 定位开销，再用原始输出和数值检查核对结果。每个项目都附有实验报告、代码入口和可追溯的证据。

| 项目 | 我的工作 | 代表性结果 |
| --- | --- | --- |
| [YALM · CUDA 推理优化](projects/yalm/README.md) | Qwen2.5-1.5B 适配、分块 Prefill、分片 Decode attention、FFN INT8、性能与质量回归 | 合入后 ABBA 对照中，INT8 的每 token 延迟降低 **30.4%–33.5%**，首 token 延迟增加 **24.4%–28.3%** |
| [HPCG · 稀疏计算与并行诊断](projects/hpcg/README.md) | 筛选 MPI/OpenMP 配置，分析 MG 阶段的本地耗时和进程等待，比较稀疏存储布局 | 提交长测 **8.13633 GFLOP/s**，实际计时 **2022.53 s**，结果标记 `VALID` |
| [HemePure · MPI、监控与 SIMD](projects/hemepure/README.md) | 固定 UnevenArms 输入，比较进程数、监控和三组 SIMD 构建，补测仅 AVX2 配置 | 同一云实例上 1 → 4 rank，仿真耗时中位数 **82.1 → 26.1 s**，加速比 **3.146×** |
| [OpenFOAM · MPI profiling](projects/openfoam/README.md) | 源码构建 v2412，验证 mpiP 计数，跑完 4-rank motorBike 基线和三次测量 | `MPI_Waitall` 累计时间中位数 **33.781 s**。`MPI_Isend`、`MPI_Irecv` 各 **1,655,048 次** |

面试阅读顺序可从 [YALM 的量化取舍](projects/yalm/README.md#结果)和 [HPCG 的配置与布局对照](projects/hpcg/README.md#结果)开始。前者展示如何分别衡量 Prefill 和 Decode，后者展示如何用重复对照解释波动。

原始题意和各项交付物见 [选拔任务摘要](docs/tasks.md)，简历表述见 [项目经历摘录](docs/resume.md)。[来源与代码范围](docs/sources.md)列出上游版本和数据出处。

## 在本机复核结果

```bash
python tools/check_evidence.py
```

Python 3.10+，仅使用标准库。该命令重新读取仓库中的 HPCG、HemePure、OpenFOAM 和 YALM 证据，核对首页中的主要指标及可重算的对照。YALM 的合入后 INT8 数据来自实验报告所记载的复测表，仓库中的原始机器汇总覆盖 Decode V2 对照。

## English overview

Four performance-engineering projects from an SCC 2027 campus selection. The main case studies are CUDA inference on an RTX 4060 Laptop GPU and HPCG profiling with MPI/OpenMP. Each project links to experiment code and measurement evidence. The reports are written in Chinese.
