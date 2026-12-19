# 来源与代码范围

仓库中的 Markdown 是面向求职读者整理的实验报告。成绩、源码和测量点对应 2026 年 10–11 月的已有记录。个人提交 PDF 和嵌套归档留在原始提交包，报告中的截图与轻量证据随作品集提供。

| 项目 | 上游来源 | 作品集所含材料 |
| --- | --- | --- |
| YALM | [andrewkchan/yalm](https://github.com/andrewkchan/yalm)，本机适配前基线 `6cd1ef6e7d6b9f724b6d98a63b273f903928ad2f` | 从提交源码中提取的新增 Prefill QK、direct-WX、分片 Decode attention 与 FFN INT8 CUDA 核，以及离线量化工具及测试。完整推理树依赖上游 YALM 和 vendor |
| HPCG | [hpcg-benchmark/hpcg](https://github.com/hpcg-benchmark/hpcg)，基线记录 `114602d458d1034faa52b71e4c15aba9b3a17698` | 实验内核、事件与归约探针、配置模型和原始基准结果。编译时需配套 HPCG 头文件和相应构建配置 |
| HemePure | [UCL-CCS/HemePure](https://github.com/UCL-CCS/HemePure/tree/0bf67b16b23b41a06507810337a445f9916d62bf)，BSD-3-Clause | 实验构建、运行、计数分析和核心探测脚本。UnevenArms 几何和原求解器从上游获取 |
| OpenFOAM | [OpenFOAM v2412](https://gitlab.com/openfoam/core/openfoam/-/tree/OpenFOAM-v2412)、[LLNL mpiP](https://github.com/LLNL/mpiP) | 源码构建脚本、算例编排、mpiP 验证与解析、结果截图。OpenFOAM、motorBike 和 mpiP 来自上游 |

第三方代码及数据的权利由各自来源保留。作品集没有附加统一许可证。公开树也不包含模型权重、评测数据集、完整云盘备份或可执行文件。OpenFOAM 文本证据中的实验主机名统一替换为 `benchmark-host`，原始计时和调用计数可用 `tools/check_evidence.py` 复核。
