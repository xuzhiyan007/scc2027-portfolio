# YALM-Qwen2.5 推理优化

[作品集首页](../../README.md) · [源码](code/) · [测量数据](evidence/)

原作者的教程通过逐步分析和改写 YALM 的 CPU/CUDA 实现，展示了大模型推理性能工程的方法。本项目将 YALM 适配到 **Qwen2.5-1.5B-Instruct**，在本地 NVIDIA RTX 4060 Laptop GPU 上研究 Prefill 的计算组织、Decode attention 和 FFN INT8 权重量化。模型适配也是项目的一部分，以下结果适用于本次受测模型、硬件和工作量。 [Fast LLM Inference From Scratch](https://andrewkchan.dev/posts/yalm.html)

YALM（Yet Another Language Model）是主要用 C++/CUDA 编写的轻量级大语言模型推理引擎。模型的前向计算由自定义代码完成，可以直接观察和修改矩阵计算、attention、KV Cache、线程分工及 GPU 执行流程。项目因此可以深入到算子实现和执行组织。

## 性能总览

以冻结的 **B0**（原 Qwen 适配实现）为参考，FP16 优化路径采用分块 Prefill、shared-K 多 Query QK、固定归约顺序与批量 PV、批量 RMSNorm 和 softmax，以及融合 Decode attention。在输入 128–2048 token 的测试中，**首 token 延迟（TTFT）由 1486–25952 ms 降至约 299–5248 ms**。

**最终方案在 CUDA 优化路径上叠加 FFN INT8 权重量化**，该实现于 2026-11-01 合入主路径。按下表的历史对照，**后续每 token 平均耗时（TPOT）由 14.3–16.5 ms/token 降至约 9.2–10.4 ms/token**，模型文件由 **3.089 GB 缩小至 1.935 GB**。单看量化本身，合入前相对同轮优化 FP16 的 TTFT 增加约 **6.8%–7.8%**。合入后，FP16 路径同时采用了 direct-WX，复测中的 TTFT 差距扩大至 **24.4%–28.3%**，INT8 的 TPOT 降幅为 **30.4%–33.5%**。 [合入后 INT8 对照](#最终方案-ffn-int8)

下表保留报告首页的跨批次参考数据，对照冻结 B0 和**合入前的 FP16 优化 + FFN INT8 实验版本**，固定输出 64 token。各版本的绝对值来自对应实验批次，合入后的同轮复测见文末。

| 输入 token | B0 TTFT / ms | FP16 优化 + INT8 TTFT / ms | TTFT 变化 | B0 TPOT / ms/token | FP16 优化 + INT8 TPOT / ms/token | TPOT 变化 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 1486 | 315 | 约 −78.8% | 14.311 | 9.173 | 约 −35.9% |
| 512 | 6052 | 1274 | 约 −79.0% | 14.763 | 9.497 | 约 −35.7% |
| 1024 | 12375 | 2607 | 约 −78.9% | 15.259 | 9.800 | 约 −35.8% |
| 2048 | 25952 | 5471 | 约 −78.9% | 16.451 | 10.445 | 约 −36.5% |

在当轮受测任务中，FP16 优化版本的汇总评分与修复后的串行参考一致，独立 INT8 实验的汇总评分也未下降。报告接下来按 Prefill 和 Decode 讲述我怎样定位瓶颈、选择改法，并用测量和回归结果决定下一步。 [任务评测结果](#最终方案-ffn-int8)

## 实验问题与测量方法

在 RTX 4060 Laptop GPU（约 8 GB 显存）上运行 Qwen2.5-1.5B-Instruct。Prefill 处理完整 prompt，可以同时计算多个已知位置，主要影响首 token 延迟（TTFT）。Decode 每步只处理一个新 token，主要影响后续每 token 平均耗时（TPOT）。

用 Nsight Systems 确定开销集中在哪些内核，再用固定输入和输出长度的请求计时验证改动。采用 A–B–B–A 顺序的实验在同一轮交替运行对照和候选，减少运行顺序的影响。下表中的 `N` 表示固定输出 token 数。各行以该次实验的对照为基准。

<a id="prefill-optimization"></a>

## 1. Prefill：从复用投影权重，到复用历史 K

**从逐 token 投影改成分块多行投影。** 原路径逐 token 执行，同一套投影权重要服务整段输入。Prompt 在开始时已经完整给定，可以让一个块内的 token 先一起完成当前层，再进入下一层。这样同一次加载的权重可以参与多行计算。调参后采用 32-token 块，投影内核以最多 8 行为一组复用权重。

**重新测量后转向长输入的 attention。** 接入多行投影后，在 2048-token 输入最后一个 32-token 块的 profiling 窗口里，QK、softmax 和 PV 合计占 GPU kernel 时间的 **56.64%**。此时多个 query 已同时可用，又会访问重叠的历史 K。我先让多个 query 在同一次 QK kernel 中执行，再让每 4 个 query 复用暂存在共享内存中的 K。对比逐 query、仅批量启动和批量加共享 K 的三种实现，观察到两步各自的效果。 [shared-K QK 内核](code/prefill_qk.cu)

**合并小算子，再回到投影。** 对 PV、RMSNorm 和 softmax，把原先逐行提交的工作放进一次 kernel 启动。PV 固定部分和的合并顺序，以便和参考路径做数值对照。attention 缩短后，长输入末尾窗口中投影的计时占比升至约 **72.84%**。此时扩到每组 16 行会让 FFN 算子变慢，编译报告中的寄存器用量也从 48 增到 96，因此保留 8 行，再尝试让线程直接处理宽加载得到的相邻数据，减少重排。 [direct-WX 投影内核](code/prefill_vector_direct.cu)

RMS 归约还修复了一处共享内存竞争。同条件 `racecheck` 报告数由 **125 降至 0**。

### Prefill 优化表

| 优化 | 改了什么 | 测量结果与验证 |
| --- | --- | --- |
| 分块多行投影（W16A32） | 块内多行复用投影权重，保留 32-token 块 | 两个主要 FFN 投影形状在合成算子测试中分别加速 **2.11×、2.13×**。本项单独的证据来自算子和集成验证 |
| shared-K 多 Query QK | 把 query 行合并提交，4 个 query 共用暂存的 K | 块起点 2016 的合成 QK 测试中，P50 由 **2.300 ms** 降至 **1.961 ms**（仅批量），再降至 **0.255 ms**（加入共享 K），整体约 **9.02×** |
| 固定归约顺序与批量 PV | 固定部分和的合并顺序，一次启动处理多行 PV | `N=2` 同轮对照，**TTFT 降低 7.01%–8.57%** |
| 批量 RMSNorm | 每行一个线程块，一次提交多行 | `N=64` 同轮对照，**TTFT 降低 11.45%–12.84%**，受检模型回归逐位一致 |
| 批量 softmax | 将 query 行并入 CUDA 网格，保留每行的因果范围 | `N=64` 同轮对照，**TTFT 降低 6.81%–8.02%**，受检模型回归逐位一致 |
| FP16 FFN direct-WX | 线程直接消费宽加载得到的相邻元素 | `N=64` 原独立对照，**TTFT 降低 16.40%–21.91%**，长输入两档 TPOT 增加，严格 Top-1 回归为 **975/976**。该内核用于优化 FP16 路径 |

<a id="decode-optimization"></a>

## 2. Decode：从分片 attention，到量化 FFN 权重

**沿历史 KV 增加并行工作。** 在前期 Decode profile 中，attention 占受测 GPU kernel 时间的比例从短输入的约 **3.83%** 增加到长输入的 **16.44%**。原路径的 QK、softmax 和 PV 分别启动，还会读写中间的分数和概率。融合可以省去这些中间读写，但单分片原型只有很少的独立线程块，实测反而变慢。我改为沿历史 KV 切成 16 片，每片计算局部最大值、指数和与加权和，然后按统一尺度合并。 [Decode attention 内核](code/decode_attention.cu)

**用整请求计时确认收益覆盖了多少工作。** 在输入 2048、输出 64 token 的对照中，分片 V2 让 TPOT 降低 **7.53%**。这档请求的首 token 仍需约 5.25 秒，后续 63 步约 0.97 秒，因此整请求 P50 降低 **1.49%**。 [Decode V2 实测汇总](evidence/decode-v2-abba.json)

**下一步选择 FFN 权重。** FP16 优化路径的短、长输入 Decode 窗口中，仅融合 W1/W3/SwiGLU 就占受测 GPU kernel 时间约 **47.5%** 和 **43.6%**。整个 FP16 模型文件为 3.089 GB，其中 W1/W2/W3 权重约占 2.312 GB。我因此优先压缩这三组权重，按输出通道量化为 INT8，加载后恢复成 FP32 数值并以 FP32 计算。Decode 每步只有一行输入，减少权重读取有机会缩短每步耗时。Prefill 已能用一次加载服务多行，新增的转换和缩放开销需要用整请求计时衡量。 [CUDA 量化内核](code/quant_ffn.cu) · [离线量化工具](code/quantize_ffn_int8.py)

### Decode 优化表

| 优化 | 改了什么 | 测量结果与验证 |
| --- | --- | --- |
| 单分片融合原型 | 将 QK、softmax、PV 融合到同一路径 | 原型变慢，后续沿 KV 历史增加分片来扩大并行度 |
| 分片 Decode attention V2 | 使用 16 个 KV 分片，融合片内计算并稳定合并局部结果 | `N=64`，输入 128 / 512 / 1024 / 2048 token 时，TPOT 分别降低 **3.41% / 3.38% / 0.70% / 7.53%**。标准自然结束回归为 **976/976 Top-1** |
| **FFN INT8（最终采用）** | 压缩 W1/W2/W3，保留 FP32 激活和累加 | 合入后相对同轮优化 FP16，**TPOT 降低 30.4%–33.5%**，**TTFT 增加 24.4%–28.3%**。模型文件由 **3.089 GB 降至 1.935 GB** |

## 最终方案 FFN INT8

下表从提交后的续写报告转录，N=64，每格 6 个样本。TTFT 为毫秒，变化相对同轮 FP16。原始 ABBA 复测目录未随现有本地归档提供，表中百分比可从报告记录及其口径核对。

| 输入 token | 优化 FP16 TTFT / ms | 最终 INT8 TTFT / ms | TTFT 增加 | TPOT 降低 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 249.783 | 320.408 | 28.27% | 33.47% |
| 512 | 1024.291 | 1298.209 | 26.74% | 32.74% |
| 1024 | 2109.175 | 2671.377 | 26.66% | 31.97% |
| 2048 | 4478.597 | 5569.515 | 24.36% | 30.43% |

[复测表 CSV](evidence/int8-merged-report.csv)

合入后的对照中，FP16 的 FFN Prefill 使用 direct-WX，最终 INT8 版本使用 W8A32 内核。输入为 1024 和 2048 token 时，INT8 的整请求 P50 分别增加 **9.07%** 和 **14.85%**。这与分阶段计时一致，长输入的 Prefill 开销可以超过 Decode 节省的时间。

按实验报告，同一套 200 题复测中，最终 INT8 在受测 GSM8K 的数值精确匹配率为 **73%**（100 题），合入后 FP16 为 **72%**。受测 CMRC2018 的 EM 为 **67% 对 66%**（100 题）。逐 token 一致性和算子验证另行记录，这些分数只描述该题集。

## 代码复核

```bash
python -m pip install numpy safetensors
python projects/yalm/code/test_quantize_ffn_int8.py
python projects/yalm/code/quantize_ffn_int8.py --help
```

以上检查覆盖量化转换。`quant_ffn.cu` 和 `quant_ffn.h` 展示可审阅的 CUDA 实现。完整模型推理需要配套的 Qwen 适配树、CUDA 及模型权重，仓库中的材料支持审阅内核和离线量化，不提供完整推理构建入口。 [上游 YALM](https://github.com/andrewkchan/yalm)
