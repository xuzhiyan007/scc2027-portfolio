# SCC 2027 选拔任务摘要

根据选拔资料第 1–4 页整理，面向作品集读者。项目背景为校内选拔，原题的提交文件命名和课程操作省略。

| 任务 | 题意 | 本仓库交付 |
| --- | --- | --- |
| HPCG Benchmark | 编译运行并优化 HPCG。实际基准计时不少于 600 秒。说明系统配置、影响因素、所做优化和实测结果。 | [实验报告](../projects/hpcg/README.md)、[提交长测](../projects/hpcg/evidence/submitted-long-run.txt)、[实验代码](../projects/hpcg/code/) |
| HemePure | CPU 版运行 UnevenArms。测 1、2、4 个 MPI 进程的耗时与 MLUPS，解释进程分工。固定 4 rank 比较 monitoring 开关，再比较默认、关闭显式 SIMD intrinsic、仅 SSE3 三种构建。 | [实验报告](../projects/hemepure/README.md)、[运行与构建代码](../projects/hemepure/code/)、[输出与统计](../projects/hemepure/evidence/) |
| OpenFOAM | 按安装文档编译 v2412，运行官方 motorBike，给出累计耗时与调用次数各前三的 MPI 函数及结果截图。 | [实验报告](../projects/openfoam/README.md)、[两组排名截图及数据](../projects/openfoam/evidence/)、[构建与分析代码](../projects/openfoam/code/) |
| YALM | 部署 C++/CUDA 推理框架，以优化缩短推理时间。说明源码路径、采取的优化和实测收益，随报告提供实现。 | [实验报告](../projects/yalm/README.md)、[FFN INT8 核心实现与量化工具](../projects/yalm/code/)、[性能资料](../projects/yalm/evidence/) |

HPL 工作目录在选拔题目之外，其中保存的是后续独立测试，未纳入这四项成绩。原提交包中的个人简介和含课程准入信息的题面留在本地。
