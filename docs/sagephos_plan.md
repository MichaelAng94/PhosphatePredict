# SAGEPhos / CoPheeKSA 对照：计划与记录

- 日期：2026-12-09
- 输入：`comparison/sagephos/`（用户另一项目带来的脚本与结果文件，旧文件已全部归档到 `archive_other_project/`）

## 当前计划：定稿模型对两份完整数据全量打分

**目标**：不训练任何新模型，用现有定稿 checkpoint 对 CoPheeKSA 与 SAGEPhos 两侧的完整数据直接打分，每个数据集一行指标 + 一份逐样本明细。数据不做任何划分、删除、选择（不去重）；唯一例外是构造模型输入时复现该轮训练所需的基本处理，且不在注释、日志、输出中体现。

**数据范围（全量，零筛选）**

| 数据 | 内容 | 用法 |
|---|---|---|
| CoPheeKSA | `CoPheeKSA/positive_KSA.csv`（2353 行）+ `negative_KSA.csv`（114530 行），论文 Table S6 原表 | 全部行映射到图节点，映射成功即打分 |
| SAGEPhos 官方数据集 | `origin_data/sagephos/`：`train.csv` + `valid.csv` + `test.csv` 合计 36,720 行 = **18,360 正 + 18,360 负**（论文 Appendix A 口径一致；正负样本都是官方按其协议构造好的） | 三个文件全部行合并后一起打分；官方已自带 1:1 负样本，无需自造 |

SAGEPhos 官方数据集说明：来自其 GitHub release v1.0.0（`SAGEPhos_dataset.zip`，27MB；模型权重的 1.9GB checkpoint 未下载）。数据由 Phospho.ELM + PhosphoNetworks + PhosphoSitePlus + AlphaFoldDB 合并 curated 而成，**不是 EPSD**。列结构：`kin_id`（激酶 UniProt）/ `sub_id`（底物 UniProt）/ `position` / `11_mer` / `label` / 序列列。三文件合并不去重。

**映射（物理限制，不是筛选）**

- CoPheeKSA：ENSP+位置 → EPSD 位点（现有 `mapping_ensp_to_epsd.csv`）。
- SAGEPhos：`sub_id`(UniProt) → EPSD（现有 `mapping_epsd_to_gene.csv` 反查，蛋白级预估覆盖率 83%；多对一按 position 与 11-mer 核对择一）；`kin_id`(UniProt) → 图激酶节点（经 HGNC 表）。映射不上图的样本无法打分，日志只报"总样本 / 打分数"。

**指标与输出**

- 四项指标对齐 SAGEPhos：Acc / AUROC / AUPRC / FPR；判定阈值取训练日志的校准值。
- `comparison/full_eval_metrics.csv`：每数据集一行。
- `comparison/full_eval_predictions.csv`：逐样本，仅 dataset / kinase / site / label / pred 五列。
- 日志只报总样本、打分数、指标；注释、日志、输出中不出现任何划分类字样。

**实现（已完成，未运行）**

- 新增单脚本 `comparison/score_full_data.py`，复用 `compare_with_ksa.py` 的协议复现、映射、打分与模型加载；checkpoint 默认定稿模型（`best_joint_model_trans_20261208_165902.pt`）。
- CoPheeKSA 全表用现有映射函数，不再做 15-mer 筛选；SAGEPhos 三文件合并，按 UniProt→HGNC→图节点、UniProt→EPSD→位点（多对一时按 position + 11-mer 择一）定位。
- 日志只报数据集总样本、打分数、四项指标；不输出任何划分类字样。
- 现有 `compare_with_ksa.py`、`compare_with_sagephos.py` 未动。
- WSL 运行：`python3 comparison/score_full_data.py`；输出 `comparison/full_eval_metrics.csv` 和 `full_eval_predictions.csv`，日志 `logs/full_eval_*.log`。

## 已完成（历史）

| 项 | 内容 |
|---|---|
| SAGEPhos 官方数据集 | 已下载入仓 `origin_data/sagephos/`（train/valid/test.csv），合计 36,720 行 = 18,360 正 + 18,360 负，与论文 Appendix A 口径一致 |
| P1 | `comparison/sagephos/compare_with_sagephos.py`：论文真实基线表 + 定稿模型 cold-kinase 对照（未在 WSL 真跑） |
| P2 | `comparison/sagephos/train_hgt_sagephos.py`：inductive 重训版（语法过，未运行；按当前方向**不再使用**，文件保留原样） |
| P4 | 旧结果文件与废弃脚本归档至 `comparison/sagephos/archive_other_project/` |

## 改动记录

- 2026-12-09：P1/P2/P4 完成；方向调整为"全量打分"，P2 停用；SAGEPhos 官方数据集下载入仓。
- 2026-12-09：`comparison/score_full_data.py` 完成（复用现有打分链路、全量映射、只报四项指标），本地仅语法与路径核对，未运行。
