# prediction/ksea_analysis.py 修改计划

> 对象：`prediction/ksea_analysis.py`（旧原型，列名与路径均已过时，且有两个函数定义互相覆盖）。
> 目标：把“模型预测位点是否复现已知激酶-底物关系”做成可运行的独立 KSEA 诊断，输出每个激酶的富集结果与重叠位点明细。
> 定位：**独立评估层**，不并入 step3 的 `total_score`、不改 step1–3 任何文件、不重跑训练。用于看模型是否偏向复现已知知识库。
> 状态：2026-12-29 计划逐条核实通过（§1 九项问题均对代码属实；§2 数据实测一致，仅备选库一处已修正）；代码未生成、未修改。

## 1. 当前脚本的问题（逐条）

读代码后确认以下问题（12-29 已逐条对代码复核属实），全部需在重写中修复：

| 问题 | 说明 |
|---|---|
| 路径常量全部错误 | `BASE_DIR = Path(__file__).parent` 是 `prediction/`，却拼 `BASE_DIR/"origin_data"`、`BASE_DIR/"predictions"`、`BASE_DIR/"ksea_results"`——这些目录都不在 `prediction/` 下。 |
| 预测列名过时 | 代码读 `Substrate_site`/`Probability`/`Kinase`，实际列是 `kinase, site, probability`；位点解析正则 `^(EP\d+)_(S|T|Y)(\d+)$` 是对的。 |
| 主流程混用两个数据库接口 | 第 618 行用 `load_kinase_database_phosphoelm('ksa_data/phosphoELM_all_2015-04.dump')`（`ksa_data/` 目录为空，文件不存在），第 621–629 行又检查 `EPSD_ID/Kinase/Position`——该文件只有 `UniProt/Position/Kinase/AA/Source`，缺 `EPSD_ID`，必然 `return` 退出，主流程跑不通。 |
| 同名函数覆盖定义 | `build_kinase_substrate_mapping`、`get_background_substrates` 各定义了两次；后者覆盖前者，实际生效的是 **UniProt 版本**，而 `run_ksea` 按 **EPSD 版本**构造 `predicted_sites`，两侧键空间不同（`UniProt_位置` vs `EPSD_位置`），**永远无法重叠**。 |
| 位点 ID 空间不统一 | 预测端是 EPSD（`EP0000009_S135`），旧数据库接口是 UniProt，需要经 `mapping_ensp_to_epsd.csv` 桥接；原脚本没有桥接。 |
| 激酶名未标准化 | 数据库 `Kinase` 直接 `str.upper()`，预测 `kinase` 是节点名（step3 里要过 `KinaseNamer.canonical()` 归一，376→375）；两侧名字空间不一致会漏匹配。 |
| 背景集口径 | 背景取“数据库全部位点”，而预测是 EPSD 空间，需明确背景 = 可映射上的预测位点全集，否则超几何检验的 N 不合理。 |
| 硬编码与死参数 | `Analysis Date: 2026-06-05` 写死在报告；`PVALUE_THRESHOLD` 定义了但没用上；matplotlib 中文注释但字体没设中文字体。 |
| `TOP_N_PREDICTIONS=None` | 默认全量，超几何检验对每个激酶全量跑没问题，但应支持按 `probability` 阈值分档评估（见 §3）。 |

## 2. 数据与接口（已核实；12-29 复测）

- 预测：`prediction/kinase_substrate_predictions.csv`，列 `kinase, site, probability`；位点 `^(EP\d+)_([STY])(\d+)$`。
- 已知对数据库（主）：`origin_data/kinase_substrate_pairs_detailed.csv`，**12-29 实测 36,861 行**，列 `EPSD_ID, UniProt, Position, Kinase, Source`——**已是 EPSD 空间，直接可用**，无需桥接。来源实测分布：PhosphoSitePlus 12,740 / RegPhos 8,294 / PSEA 6,874 / Phospho.ELM 4,495 / PostMod 4,458（`Source` 列保留来源便于分层）。
- 备选库：`origin_data/` 下**仅存在 `PhosphoSitePlus.txt`**（12-29 核实，Phospho.ELM/PSEA/RegPhos/PostMod 的 .txt 均不存在）；来源分层直接用 detailed CSV 的 `Source` 列即可，不依赖 txt。
- 桥接（UniProt 库才需要）：`origin_data/mapping_ensp_to_epsd.csv`（列 `ensp_id,uniprot_id,position,epsd_id`，实测 1,446 条）。
- 底物基因：`origin_data/mapping_epsd_to_gene.csv`（列 `epsd_id,uniprot_id,gene_symbol`），用于把重叠位点展开到关系级。
- 激酶名归一：`data_prep/kinase_names.py` 的 `KinaseNamer`（step3 已用，保持一致）。
- 输出目录：`prediction/ksea_results/`（现不存在，需 `mkdir`；`ksa_data/` 同样不存在，§1 中引用其 dump 的旧接口为死代码）。

## 3. 统计口径（重写定义）

KSEA 检验：对每个已知激酶 K，看它“已知底物位点集合”是否在“模型预测位点集合”中富集。

- 集合键统一为 `EPSD_ID_position`（数据库与预测都是 EPSD 空间，直接用；如未来引入 UniProt 库，经 `mapping_ensp_to_epsd.csv` 桥接）。
- **预测集合**：默认取全量预测位点；同时支持按 `probability` 分档（≥0.5 / ≥0.8 / Top-N）分别跑一遍，看高置信预测是否富集更强（这直接回答“模型分数越高越像已知知识库吗”）。
- **已知集合**：数据库里 `Kinase` 归一到同一名字空间后的位点集合；每个激酶一个集合。
- **背景 N**：可映射上的全部预测位点集合（不是数据库全集），保证超几何检验 N 与预测空间一致。
- **检验**：`stats.hypergeom.sf(overlap-1, N, m, n)`（N=背景，m=已知，n=预测），BH-FDR 校正；保留 `overlap_sites` 明细。
- 自磷酸化（`kinase == substrate_gene`）在 KSEA 里保留原样——它回答的是“已知该激酶是否磷酸化自身底物”，与 step3 的隔离口径不同，需在报告里说明，不套用 step3 的自磷酸化剔除。

## 4. 脚本结构（重写）

`prediction/ksea_analysis.py` 重写为单一主脚本，函数不重名、不覆盖：

| 函数 | 作用 |
|---|---|
| `load_predictions(path, prob_threshold)` | 读 `kinase,site,probability`，校验位点正则，返回按概率过滤后的预测位点集合（EPSD 空间） |
| `load_kinase_db(path)` | 读 `kinase_substrate_pairs_detailed.csv`，`Kinase` 过 `KinaseNamer.canonical()`，构造 `{kinase: set(EPSD_position)}` 与 `source` 分层 |
| `build_background(predicted_sites)` | 背景 = 预测位点全集 |
| `hypergeom_test(predicted, known, background, kinase)` | 超几何检验 + `log2ES`，返回含 `overlap_sites` 的 dict |
| `run_ksea(predicted_sets_by_threshold)` | 对每个概率档 × 每个激酶跑检验，BH-FDR，结果 concat |
| `attach_overlap_detail(results)` | 把 `overlap_sites` 展开到关系级（经 `mapping_epsd_to_gene.csv` 取 `gene_symbol`） |
| `write_outputs()` | 落盘 CSV + JSON + 文本报告 |
| `plot_results()` | 可选图（matplotlib/seaborn 缺失时跳过，不报错） |

删除：`load_kinase_database_phosphoelm`（指向不存在的 dump）、重复的 `build_kinase_substrate_mapping`/`get_background_substrates`（UniProt 版）、`PVALUE_THRESHOLD`、写死日期。

## 5. 输出（`prediction/ksea_results/`）

| 文件 | 内容 |
|---|---|
| `ksea_results.csv` | kinase、known_substrates、predicted_matches、overlap_sites、enrichment_score、log2ES、p_value、FDR、significant，按概率档一行组（加 `prob_tier` 列） |
| `ksea_overlap_detail.csv` | 每个重叠位点的 激酶、底物 EPSD、基因、位点、probability、来源库 |
| `ksea_kinase_sets.json` | 每个激酶归一后的已知位点集合（溯源用） |
| `ksea_summary.md` | 计数摘要 + 各概率档显著激酶数 + Top 10 富集 + 自磷酸化说明 |

## 6. 与 step3 的关系

- KSEA 只回答“模型预测是否复现已知知识库”，是**独立诊断**，不进入 step3 评分。
- 输入只共用预测文件与映射表，不读取、不写 step3 的 `step3_results/`。
- 结论方向：若高概率档的富集显著高于低概率档，说明模型概率与已知知识库一致；若差异小或倒挂，说明模型学到的是预测列之外的信号。报告里只陈述，不下“验证通过/不通过”的门槛性结论。

## 7. 实施步骤（按优先级）

1. **P0 路径与列名**：修 `BASE_DIR`/输出目录、预测列名、数据库列名；`py_compile` 过。
2. **P1 键空间统一**：预测与数据库统一到 `EPSD_position`，删除 UniProt 死代码；激酶名过 `KinaseNamer`。
3. **P2 主流程跑通**：全量预测 × 全量数据库跑一遍超几何检验 + BH-FDR，出 `ksea_results.csv`。
4. **P3 概率分档**：按 ≥0.5 / ≥0.8 / Top-N 三档分别跑，比较富集强度，写入报告。
5. **P4 重叠明细与分层**：展开关系级明细、按 `Source` 分层（PhosphoSitePlus 为主），可选图。

## 8. 暂缓

- UniProt 空间数据库（PhosphoSitePlus 原始等）若需要，经 `mapping_ensp_to_epsd.csv` 桥接，另立任务。
- 不做 KSEA 的活性化解读（那是磷酸化组学输入的事，本脚本只用预测概率）。
- 不并入 step3，不修改 step1–3。
