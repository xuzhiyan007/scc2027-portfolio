# YALM：Qwen2.5 的 CUDA 推理优化

[作品集首页](../../README.md) · [源码](code/) · [测量数据](evidence/)

## 实验问题

在 RTX 4060 Laptop GPU（约 8 GB 显存）上运行 Qwen2.5-1.5B-Instruct，分别衡量首 token 延迟（TTFT）、后续每 token 延迟（TPOT）和整请求延迟。在相同 prompt 和生成长度下，使用 A–B–B–A 顺序交换基线与候选，减少运行先后顺序的干扰。

## 实现

- **Prefill**：以多行分块复用投影权重，让多个 query 复用历史 K，对 PV、RMSNorm 和 softmax 做批量处理。direct-WX 的连续宽加载减少 lane 数据重排，原严格 Top-1 回归为 975/976，对这条路径保留了差异记录。 [QK 内核](code/prefill_qk.cu) · [direct-WX 内核](code/prefill_vector_direct.cu)
- **Decode**：沿历史 KV 长度分片，对各分片执行在线 softmax 和加权累加，再按局部最大值和指数和合并，扩大单 token 阶段的并行空间。标准自然结束回归中，融合 V2 在 976/976 个位置保持 Top-1 一致。 [分片 attention 内核](code/decode_attention.cu)
- **FFN INT8**：仅压缩 W1/W2/W3 权重，按输出通道计算 FP32 缩放因子，激活与累加保持 FP32。转换阶段使用对称的 `[-127,127]` 权重区间，零行使用 1 作为缩放因子。运行阶段以读取量和反量化开销的实际对照评价取舍。 [CUDA 实现](code/quant_ffn.cu) · [量化转换器](code/quantize_ffn_int8.py)

## 结果

### Decode attention V2 的 ABBA 对照

固定 64 个输出 token，每组 6 个样本，延迟按 P50 比较。L2048 的 TPOT 降低约 **7.53%**，而整请求耗时降低约 **1.49%**。这一档的请求总耗时主要由 Prefill 决定。 [机器汇总](evidence/decode-v2-abba.json)

### FFN INT8 合入路径复测

下表从提交后的续写报告转录，N=64，每格 6 个样本。TTFT 为毫秒，变化相对同轮 FP16。原始 ABBA 复测目录未随现有本地归档提供，表中百分比可从报告记录及其口径核对。

| 输入 token | FP16 TTFT / ms | INT8 TTFT / ms | TTFT 增加 | TPOT 降低 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 249.783 | 320.408 | 28.27% | 33.47% |
| 512 | 1024.291 | 1298.209 | 26.74% | 32.74% |
| 1024 | 2109.175 | 2671.377 | 26.66% | 31.97% |
| 2048 | 4478.597 | 5569.515 | 24.36% | 30.43% |

[复测表 CSV](evidence/int8-merged-report.csv)

在合入路径中，FP16 Prefill 使用 direct-WX，而 INT8 走 W8A32 核。L1024 和 L2048 的整请求 P50 分别增加 9.07% 和 14.85%。模型文件由约 3.089 GB 降至 1.935 GB。量化后生成序列可能和 FP16 不同，因此模型任务分数、逐 token 回归与算子正确性分别衡量。

## 代码复核

```bash
python -m pip install numpy safetensors
python projects/yalm/code/test_quantize_ffn_int8.py
python projects/yalm/code/quantize_ffn_int8.py --help
```

以上检查覆盖量化转换。`quant_ffn.cu` 和 `quant_ffn.h` 展示可审阅的 CUDA 实现。完整模型推理需要配套的 Qwen 适配树、CUDA 及模型权重，仓库中的材料支持审阅内核和离线量化，不提供完整推理构建入口。 [上游 YALM](https://github.com/andrewkchan/yalm)
