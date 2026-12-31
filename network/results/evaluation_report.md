# 离图路径重新验收（2026-12-31 15:15）

依据 `docs/site_expansion_network_plan.md` §5.4：验收位点来自实验观测标注且不在旧图，按是否与 KinoPlex 池重叠分组，对照含仅序列窗口与仅蛋白特征路径，候选激酶固定为模型库 376 个。

- 自检（图内表示回放）：11,354 个位点，Spearman 中位 1.000，Top-5 重叠 0.977
- 离图表示回放：11,354 个位点，Spearman 中位 0.618，Top-5 重叠 0.099
- 验收位点：774 个（B 层观测位点且标注激酶在模型库内）；重叠 KinoPlex 393，不重叠 381；每位点标注数均值 1.00

| 分组 | 残基 | 位点 | 路径 | 平均 AP | 随机基线 AP | 中位排名 | Hits@5 |
|---|---|---|---|---|---|---|---|
| no_kinoplex | ALL | 381 | offgraph | 0.045 | 0.003 | 134.0 | 0.031 |
| no_kinoplex | S | 217 | offgraph | 0.036 | 0.003 | 136.0 | 0.023 |
| no_kinoplex | T | 51 | offgraph | 0.131 | 0.003 | 172.0 | 0.118 |
| no_kinoplex | Y | 113 | offgraph | 0.021 | 0.003 | 121.0 | 0.009 |
| no_kinoplex | ALL | 381 | protein_only | 0.042 | 0.003 | 162.0 | 0.034 |
| no_kinoplex | S | 217 | protein_only | 0.037 | 0.003 | 133.0 | 0.028 |
| no_kinoplex | T | 51 | protein_only | 0.130 | 0.003 | 182.0 | 0.137 |
| no_kinoplex | Y | 113 | protein_only | 0.010 | 0.003 | 193.0 | 0.000 |
| no_kinoplex | ALL | 381 | seq_only | 0.041 | 0.003 | 90.0 | 0.055 |
| no_kinoplex | S | 217 | seq_only | 0.013 | 0.003 | 203.0 | 0.005 |
| no_kinoplex | T | 51 | seq_only | 0.041 | 0.003 | 134.0 | 0.039 |
| no_kinoplex | Y | 113 | seq_only | 0.095 | 0.003 | 24.0 | 0.159 |
| overlap_kinoplex | ALL | 393 | offgraph | 0.106 | 0.003 | 110.0 | 0.102 |
| overlap_kinoplex | S | 302 | offgraph | 0.092 | 0.003 | 109.5 | 0.089 |
| overlap_kinoplex | T | 91 | offgraph | 0.152 | 0.003 | 114.0 | 0.143 |
| overlap_kinoplex | ALL | 393 | protein_only | 0.095 | 0.003 | 119.0 | 0.102 |
| overlap_kinoplex | S | 302 | protein_only | 0.078 | 0.003 | 118.0 | 0.089 |
| overlap_kinoplex | T | 91 | protein_only | 0.151 | 0.003 | 138.0 | 0.143 |
| overlap_kinoplex | ALL | 393 | seq_only | 0.071 | 0.003 | 129.0 | 0.097 |
| overlap_kinoplex | S | 302 | seq_only | 0.075 | 0.003 | 142.5 | 0.106 |
| overlap_kinoplex | T | 91 | seq_only | 0.055 | 0.003 | 114.0 | 0.066 |

## Gate 判定（§5.4：候选路径须不逊于仅序列窗口对照）

| 分组 / 残基 / 路径 | 平均 AP | seq_only AP | 是否通过 |
|---|---|---|---|
| no_kinoplex/ALL/offgraph | 0.045 | 0.041 | 通过 |
| no_kinoplex/ALL/protein_only | 0.042 | 0.041 | 通过 |
| no_kinoplex/ALL/seq_only | 0.041 | 0.041 | 通过 |
| no_kinoplex/S/offgraph | 0.036 | 0.013 | 通过 |
| no_kinoplex/S/protein_only | 0.037 | 0.013 | 通过 |
| no_kinoplex/S/seq_only | 0.013 | 0.013 | 通过 |
| no_kinoplex/T/offgraph | 0.131 | 0.041 | 通过 |
| no_kinoplex/T/protein_only | 0.131 | 0.041 | 通过 |
| no_kinoplex/T/seq_only | 0.041 | 0.041 | 通过 |
| no_kinoplex/Y/offgraph | 0.021 | 0.095 | 未通过 |
| no_kinoplex/Y/protein_only | 0.009 | 0.095 | 未通过 |
| no_kinoplex/Y/seq_only | 0.095 | 0.095 | 通过 |
| overlap_kinoplex/ALL/offgraph | 0.106 | 0.071 | 通过 |
| overlap_kinoplex/ALL/protein_only | 0.095 | 0.071 | 通过 |
| overlap_kinoplex/ALL/seq_only | 0.071 | 0.071 | 通过 |
| overlap_kinoplex/S/offgraph | 0.092 | 0.075 | 通过 |
| overlap_kinoplex/S/protein_only | 0.078 | 0.075 | 通过 |
| overlap_kinoplex/S/seq_only | 0.075 | 0.075 | 通过 |
| overlap_kinoplex/T/offgraph | 0.152 | 0.055 | 通过 |
| overlap_kinoplex/T/protein_only | 0.151 | 0.055 | 通过 |
| overlap_kinoplex/T/seq_only | 0.055 | 0.055 | 通过 |

## 配对比较（逐位点 AP 差值，相对仅序列窗口）

| 分组 | 残基 | 路径 | 位点 | 平均 AP 差值 | Wilcoxon p |
|---|---|---|---|---|---|
| no_kinoplex | S | offgraph | 217 | +0.024 | 0.00011 |
| no_kinoplex | S | protein_only | 217 | +0.025 | 0.0021 |
| no_kinoplex | T | offgraph | 51 | +0.090 | 0.97 |
| no_kinoplex | T | protein_only | 51 | +0.089 | 0.7 |
| no_kinoplex | Y | offgraph | 113 | -0.074 | 2.4e-11 |
| no_kinoplex | Y | protein_only | 113 | -0.086 | 1.3e-17 |
| overlap_kinoplex | S | offgraph | 302 | +0.016 | 0.98 |
| overlap_kinoplex | S | protein_only | 302 | +0.003 | 0.49 |
| overlap_kinoplex | T | offgraph | 91 | +0.097 | 0.59 |
| overlap_kinoplex | T | protein_only | 91 | +0.096 | 0.88 |

说明：`offgraph` 为完整离图路径（site_proj + motif），`seq_only` 只用 31 aa 窗口编码，`protein_only` 只用全长蛋白 ESMC；随机基线为每位点标注数/候选数。标签来自 EPSD、PSP 与 UniProt MOD_RES 观测注释，未进入旧图训练，也未使用模型输出。