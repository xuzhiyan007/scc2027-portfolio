# 简历项目经历摘录

## GPU / 推理系统方向

**YALM CUDA 推理优化 · C++ / CUDA / Python**

- 在 RTX 4060 Laptop GPU 上适配 Qwen2.5-1.5B，开展分块 Prefill、shared-K QK、批量算子和 split-KV Decode attention 的性能实验，使用固定输入和 ABBA 顺序比较延迟。
- 实现 FFN 的逐输出通道 INT8 权重量化和 CUDA 反量化路径。合入后对照中 TPOT 降低 **30.4%–33.5%**，TTFT 增加 **24.4%–28.3%**，据此解释长输入与短输入的延迟取舍。
- 用反量化 FP32 参考检查量化算子，分别记录 Top-1 回归和任务评分。讨论实现路径的性能收益、浮点差异和回归采用条件。 [项目报告](../projects/yalm/README.md)

## HPC / 并行计算方向

**HPCG 性能诊断 · MPI / OpenMP / C++**

- 固定网格规模扫描 MPI/OpenMP 配置，结合 MG 分项和 rank 事件分析扩展效率。提交长测在 16 rank、每 rank 1 线程下取得 **8.13633 GFLOP/s**，实际计时 **2022.53 s**，通过基准验证。
- 对紧凑 CSR 做同规模前后对照，记录同一控制版本在两次运行之间 **7.78%** 的波动，并将不足 600 秒的候选结果保留为调优数据。 [项目报告](../projects/hpcg/README.md)

**MPI 仿真评测 · HemePure / OpenFOAM / mpiP**

- 在同一云实例对 UnevenArms 做 1/2/4 rank 重复测试，4 rank 相比 1 rank 取得 **3.146×** 仿真段加速。另以固定进程数隔离监控和显式 intrinsic 编译选项的影响。 [HemePure 报告](../projects/hemepure/README.md)
- 构建 OpenFOAM v2412，使用 mpiP 分析 4-rank motorBike 的 500 步求解。验证三轮调用计数和主要场哈希，识别 `MPI_Waitall` 为累计耗时最高的 MPI 函数。 [OpenFOAM 报告](../projects/openfoam/README.md)
