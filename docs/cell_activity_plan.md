# 细胞层面激酶活性推断：计划

- 日期：2026-12-30
- 定位：独立应用层。用现有模型对细胞系磷酸化组数据推断激酶活性，与 KinoPlex 细胞层面结果及公开激酶活性评分对照。不改 step1–4、不重训、不并入任何评分。
- 状态：计划完成，未实施。

## 数据源（P0 核实后定稿）

| 来源 | 内容 | 用法 |
|---|---|---|
| 33 细胞系磷酸化组图谱（Koenig et al., Nat Struct Mol Biol 2026, PMC13672073） | 33 个人类细胞系、>20 万位点定量，含磷酸化化学计量与激酶活性评分 Cscore | **主数据**：现成位点定量表可直接读；Cscore 作对照基线 |
| K562 磷酸化组（MassIVE MSV000099698，KinoPlex 论文） | 原始质谱 | 暂缓：原始 MS 处理门槛高，仅当主数据不够时启用 |
| 仓内预测 | `prediction/kinase_substrate_predictions.csv`（kinase/site/probability） | 激酶归属打分 |
| 仓内映射 | `mapping_epsd_to_gene.csv`、`KinaseNamer` | 位点/激酶名空间对齐 |

P0 需核实：图谱定量表的下载入口与许可、位点标识格式（UniProt+位置 或 序列）、与我们位点空间的交集规模、Cscore 是否随文发布。

## 方法

1. 位点对齐：图谱位点 → 我方位点空间（UniProt/序列对位，同 AFK 轮链路）。
2. 激酶归属：对齐位点上的我方概率，按阈值与排名两种口径确定归属，形成（细胞系 × 激酶）的归属位点集。
3. 活性分数：每细胞系每激酶，将归属位点的定量（强度或化学计量）聚合为活性分数（均值/中位数/富集检验三口径并列，P1 定）。
4. 对照：与 Cscore 的逐激酶相关；与 KinoPlex 规则归属（`kinoplex_assign_pairs.csv`）重构的活性分数相关；已知通路标记与细胞系身份的区分度。

## 指标

- 位点交集率、逐激酶可评分数（覆盖诊断）。
- 与 Cscore / KinoPlex 归属的一致性（Spearman、Top-K 重叠）。
- 激酶活性谱对细胞系来源（组织/癌种）的区分度（简单分类或聚类纯度）。
- 有抑制剂数据的激酶：活性分数与药物敏感性的对应（若图谱附药物数据则做，否则记暂缓）。

## 脚本结构（全部新目录 `cell_analysis/`，不触碰现有代码）

- `cell_analysis/cell_activity_step1_prepare.py`：下载/读取图谱定量表，位点对齐，输出对齐后矩阵。
- `cell_analysis/cell_activity_step2_score.py`：激酶归属 + 活性分数 + 对照指标，输出到 `cell_analysis/results/`。
- 输出：`kinase_activity_matrix.csv`（细胞系 × 激酶活性）、`vs_cscore.csv`、`vs_kinoplex.csv`、`report.md`。

## 实施步骤

1. P0 数据核实（只读下载入口与格式，不下载大文件）；结果回写本节。
2. P1 `step1_prepare` 生成对齐矩阵。
3. P2 `step2_score` 出活性矩阵与对照。
4. P3 结果分析写入本文档"对照结果"节。

## 暂缓项

- K562 原始质谱处理；Y 位点（我方模型为 S/T）；在线可视化/数据库形态；药物敏感性扩展（视图谱附带数据而定）。
