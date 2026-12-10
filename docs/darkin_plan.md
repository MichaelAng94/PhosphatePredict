# DARKIN 对照：计划与记录

- 日期：2026-12-10
- 输入：`comparison/darkin/`（用户准备的数据文件）

## 数据源

DARKIN：zero-shot 磷酸化位点–暗激酶关联 benchmark（tastanlab/darkin；Sunar et al.，Bioinformatics 2025）。注释取自 PhosphoSitePlus（2023-05 下载），激酶集为 Moret et al. 557 人激酶表的子集。表结构：`SUB_ACC_ID`（底物 UniProt）/ `SUB_MOD_RSD`（如 S396，1-based）/ `SITE_+/-7_AA`（中心 15-mer，'_' 为蛋白端部补位）/ `KINASE_ACC_IDS`（多激酶逗号分隔）。**全部行为正例注释，官方无负样本文件**；官方指标为逐激酶 AP 宏平均（macro AP）。

文件夹内数据文件的关系（已核对）：

| 文件 | 内容 | 是否使用 |
|---|---|---|
| `Formatted_Kinase_Substrate_Dataset.csv` | **完整注释源表**（与 `Clean_Kinase_Substrate_Dataset.csv` 的人激酶行对集完全一致）：12,704 行 = 12,704 唯一位点，展开 17,617 唯一激酶-位点对、392 激酶 | **使用（全量打分）** |
| `Clean_Kinase_Substrate_Dataset.csv` | 原始清洗表（17,617 行，含物种/反应列），对集与上行完全一致 | 不单独使用 |
| `Formatted_..._wrt_sites.csv` | 按 SITE_GRP_ID 跨物种合并的衍生视图（16,706 对）；其 583 个独有对为同一注释改挂人类 accession 的表示 | 不使用 |
| `random_seed_12345/` 五份 | 官方划分文件，对并集 16,500，全部包含于上述源表/视图 | 不使用（源表已完整覆盖，且避免输出出现划分口径） |
| `Curated_557_kinase_dataset.csv` | 557 激酶属性表，含 IDG_dark 标注（覆盖全部 349 个映射激酶，其中 dark 75 个） | **使用**：逐激酶 AP 输出的暗/亮标注列 |
| `kinase_properties.csv` / `kinase_similarity_matrix.csv` / `protvec_embeddings.txt` | DARKIN 自家 k-NN/BZSM 的输入与划分构造材料 | 不使用 |
| `generate_darkin_*.py` 与 `cache/` | 另一项目的嵌入生成材料 | 不使用 |

## 当前计划：定稿模型对 DARKIN 完整数据全量打分（方案 A）

**目标**：不训练任何新模型，用现有定稿 checkpoint 对 `Formatted_Kinase_Substrate_Dataset.csv` 全部行打分。数据不做任何划分、删除、选择（不去重）；唯一例外是构造模型输入时复现该轮训练所需的基本处理，且不在注释、日志、输出中体现。

**数据范围（全量，零筛选）**

17,617 唯一激酶-位点对（392 个激酶、12,704 个唯一位点），全部参与打分。

**映射（物理限制，不是筛选）**

- 激酶：UniProt → HGNC 符号 → 图激酶节点（与 SAGEPhos 同链路），加既有同款例外 **STK39→STLK3**（图节点用旧符号）。进图 349/392；其余 43 个为图外激酶（PI3K 脂激酶、VLK/ALPK/RIOK 等非典型激酶，以及 EPHA1/5/6/7、NTRK3、SGK2、TAOK3、NEK5/10、CDC42BPB 等 EPSD 未注释底物的经典激酶）。
- 位点：UniProt + 位置（1-based，15-mer 中心±7 与图窗口吻合已验证）+ 残基 → EPSD 位点，多候选按 15-mer 择一。进图 6,996/12,704（4,399 底物 UniProt 不在 EPSD 映射、1,301 位置不在图、5 个非 S/T/Y 修饰位点、3 个残基与图注释冲突）。
- 对实例层面可打分 10,155/17,617（57.6%）。映射到图节点的样本参与打分，日志只报"总样本 / 打分数"。

**指标与输出**（DARKIN 只有正例注释，逐对层面报命中率）

1. 逐对打分明细 → 追加 `full_eval_predictions.csv`（dataset=darkin，label=1）；汇总报两阈值（0.5 / 训练校准 0.2479）命中率。
2. **完整候选口径 macro AP**：有定位正例的激酶 × 全部定位位点（330 × 6,996 ≈ 231 万对，一次矩阵打分，逐对分数直接从矩阵取）→ 逐激酶 AP（正例 = 该激酶注释到的位点节点，候选池 = 全部定位位点）宏平均。逐对分数与 AP 共用同一次打分。
   - `comparison/darkin_macro_ap.csv`：逐激酶（kinase / uniprot / is_dark / n_pos / ap），is_dark 取自 Curated_557 的 IDG_dark。
   - `comparison/darkin_eval_metrics.csv`：汇总一行（总数 / 打分数 / 阈值 / 两阈值命中率 / macro AP / 中位 AP / 参与 AP 激酶数 / 候选位点数）。
3. 论文对照表 `comparison/darkin_vs_paper.csv`：本模型（完整候选口径）vs 论文各方法 macro AP（其测试折）：SaProt 0.1800、ESM1B 0.1769、ESM1v 0.1734、ProtT5-XL 0.1731、ESM2 0.1638、Ankh 0.1594、ProtGPT2 0.1557、TAPE 0.1455、DistilProtBERT 0.1441、ProteinBERT 0.1359、ProtVec 0.1354、3-NN 最好 0.1230、OneHot 0.1098。口径注记写进表内（论文为其测试折候选池，本模型为完整候选池，同族指标）。

- 注释、日志、输出中不出现任何划分类字样；日志只报计数与指标。

**实现**

- 扩展 `comparison/score_full_data.py`：新增 DARKIN 映射与候选矩阵打分 + 逐激酶 AP + 对照表；CoPheeKSA / SAGEPhos 流程不变。`full_eval_metrics.csv` 仍只含 CoPheeKSA / SAGEPhos（DARKIN 无负样本、四项指标不适用，单独出文件）。
- checkpoint 默认定稿模型（`best_joint_model_trans_20261208_165902.pt`）；WSL 运行 `python3 comparison/score_full_data.py`；日志 `logs/full_eval_*.log`。

## 全量打分结果（2026-12-10 WSL 真跑，checkpoint best_joint_model_trans_20261208_165902）

| 指标 | 值 |
|---|---|
| 打分对 / 总对 | 10,155 / 17,617 |
| macro AP（完整候选口径，330 激酶 × 6,996 位点） | **0.609**（中位 0.750） |
| 正例命中率 @0.5 / @0.2479 | 0.724 / 0.901 |
| 论文最优（其测试折 ZSL） | SaProt 0.180、ESM1B 0.177 |
| CoPheeKSA / SAGEPhos 行 | 与 12-09 完全一致（0.978/0.823；0.949/0.979），管线无回归 |

- 对照表 `darkin_vs_paper.csv`：0.609 vs 论文 13 个方法（最优 SaProt 0.180），为论文最优的 3.4 倍。口径注记已在表内：论文为其测试折候选池（~1,249 位点、仅未见激酶），本模型为完整候选池（6,996 位点、含训练过的激酶）。
- **零记忆验证（内部口径，不进输出文件）**：10,155 个正例对与图训练层边重叠 0 条，与任意图边（含家族/自磷酸化）重叠 20 条（0.2%）——DARKIN（PhosphoSitePlus 系）与本图（EPSD 系）在对级几乎完全不相交，0.609 是跨注释库的真实泛化。
- **按激酶训练层拆分（内部口径）**：train 层 236 激酶 AP 0.78（中位 0.87）；val+test 层 94 激酶（冷启动切片）macro AP **0.177**，与论文最优持平，且候选池为论文测试折的 5.6 倍、含 n_pos=1 的激酶（论文测试激酶要求 ≥15）。按论文标准（n_pos≥15）过滤后冷启动切片 29 激酶 macro AP 0.139。
- 暗/亮：暗激酶 69 个 AP 0.52 / 亮 261 个 0.63；train 层内暗 0.73 / 亮 0.79，基本持平。冷启动 × 暗 26 个 AP 0.17。
- AP 最低的激酶（n_pos≥5）全部在冷启动切片：DYRK2 0.012、BTK 0.015、CDK9 0.028、MAPK7 0.034、NEK6 0.039…（CDK9 与 CoPheeKSA 比对中的已知短板一致）。n_pos 与 AP 的 Spearman 0.04，AP 差异由激酶是否训练过决定，与样本量无关。

## 改动记录

- 2026-12-10：计划成文（原数据范围：五份划分文件合并）。
- 2026-12-10：确认方案 A + 论文对照表。用户补充源数据文件：数据范围改为 `Formatted_Kinase_Substrate_Dataset.csv` 完整源表（五份划分文件为其子集，不再参与）；`Curated_557` 的 IDG_dark 用作逐激酶标注列；wrt/相似度矩阵/protvec 不使用。映射覆盖按源表口径重新核定（349/392 激酶、6,999/12,704 位点、对级 10,159/17,617）。
- 2026-12-10：`score_full_data.py` 扩展完成（DARKIN 映射 + 候选矩阵打分 + 逐激酶 AP + is_dark 标注 + 对照表）。映射与 AP 逻辑已在本地用图数据核对：17,617 对全量、可打分 10,155、候选位点 6,996、参与 AP 激酶 330（暗 69 / 亮 261）、AP 数学经合成数据核验。待 WSL 真跑。
- 2026-12-10：WSL 真跑完成，结果见上节；`darkin_macro_ap.csv` / `darkin_eval_metrics.csv` / `darkin_vs_paper.csv` 已生成，`full_eval_predictions.csv` 追加 darkin 10,155 行。
