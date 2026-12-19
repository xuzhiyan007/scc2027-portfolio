# OpenFOAM：用 mpiP 测量 motorBike 的 MPI 调用

[作品集首页](../../README.md) · [源码](code/) · [原始报告与数据](evidence/)

## 环境与执行

在 Ubuntu 22.04 云实例上源码构建 OpenCFD v2412，GCC 11.4、Open MPI 4.1.2、双精度、32 位标签、Opt。mpiP 的源码下载标签为 v3.6.0，二进制报告自报 3.5.0。用可预测的 MPI 调用数小程序先验证报告解析，再复制官方 motorBike 为四个独立运行目录。

使用四分区 `hierarchical (2 2 1)`，在相同的 353,734 单元网格和初始场上运行一次基线与三次 mpiP 测量，每轮 500 步。测量包围 `simpleFoam` 生命周期，包括教程后处理。网格生成和初始势流求解在测量之外。

```bash
mpirun --bind-to core --map-by core -np 4 \
  env LD_PRELOAD=/opt/mpiP/3.6.0/lib/libmpiP.so MPIP='-k 0 -t 0 -e' \
  simpleFoam -parallel -decomposeParDict system/decomposeParDict.4
```

## 结果

| 按累计时间排名 | 函数 | 三轮中位数 / s |
| ---: | --- | ---: |
| 1 | `MPI_Waitall` | 33.780978 |
| 2 | `MPI_Bcast` | 3.216240 |
| 3 | `MPI_Allreduce` | 2.711987 |

| 按调用次数排名 | 函数 | 每轮四进程合计 |
| ---: | --- | ---: |
| 并列 1 | `MPI_Isend` | 1,655,048 |
| 并列 1 | `MPI_Irecv` | 1,655,048 |
| 3 | `MPI_Waitall` | 662,774 |

![第 1 轮 mpiP 累计时间表](evidence/profile-1-time.png)

![第 1 轮 mpiP 原始调用次数表](evidence/profile-1-counts.png)

截图为保存下来的原始 mpiP 文本查看页。时间表的原单位为毫秒，截图展示第 1 轮，正文以三轮中位数回答题目。调用表中的 `*` 表示所有 rank 的累计值。`MPI_Waitall` 时间包含等待未完成请求。 [完整排名 CSV](evidence/mpi-functions-summary.csv)

![MPI 排名汇总图](evidence/mpi-summary.png)

## 验证与复现

初始场哈希一致，四轮均正常跑满 500 步，主要输出场的哈希复核一致。通用 `checkMesh` 报告了 13 个物理边界偏斜面。使用教程 `meshQualityDict` 复查时，九项质量限制均无违规。每次仍有 500 条 `bounding omega` 消息，结果用于比较固定工作量的 MPI 表现。 [网格检查日志](evidence/log.checkMesh.meshQuality) · [正式测量前的 MPI 计数验证](evidence/mpi-smoke.mpiP) · [初始场和第 500 步的 SHA256 对比](evidence/field-comparison.json) · [基线残差图](evidence/residual-history.png)

[构建脚本](code/build_openfoam.sh)与 [运行器](code/run_experiments.py)保留了原 Linux 安装目录约定。可在普通机器上利用已保存的结果 JSON 与日志重新生成汇总表：

```bash
python projects/openfoam/code/summarize_results.py projects/openfoam/evidence/runs --output build/openfoam
```

首页的证据校验工具同时直接解析三份 `.mpiP` 文件，独立检查排名和计数。
