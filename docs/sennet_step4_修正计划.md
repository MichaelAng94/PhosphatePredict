# aging_analysis_step4_sennet_analysis.py 修改计划

> 对象：`aging_analysis/sennet_fetch.py`、`aging_analysis/aging_analysis_step4_sennet_prepare.py`、`aging_analysis/aging_analysis_step4_sennet_analysis.py`（均已落地，待按 §5–§7 修订）。
> 目标：用 SenNet 人源单核 RNA-seq 独立评估**模型预测的激酶–底物关系本身**——表达可行性、相对共表达一致性、已知关系排序校准。不评估"磷酸化与衰老的关联"，不并入 step3 评分，不重跑 step1–3。
> 上游：`prediction/kinase_substrate_predictions.csv`、`origin_data/mapping_epsd_to_gene.csv`、`aging_analysis/step3_results/{high_confidence_aging_pairs,high_confidence_strict}.csv`、`docs/geo_step3_核心关系文献复核.md`（仅作对照名单与文献等级）。
> 状态：2026-12-29 首轮主分析已跑完（人源肺单核 27 个成人供体）；2026-12-31 已按 §5–§7 的纠正口径完成代码修订与重跑（P0–P3 全部落地，P4 细胞类型层仍可选未做），并完成 §11 的扩展层补充运行。

## 1. 数据可行性（2026-12-28 核实，12-29 复核）

**关键事实：SenNet 的 `RNAseq` / `RNAseq (with probes)` 是原始测序数据集，没有表达矩阵。** 处理后数据集类型为 **`RNAseq [Salmon]`**（`dataset_category = codcc-processed`），文件路径固定为：

- `https://assets.api.sennetconsortium.org/{uuid}/expr.h5ad`（表达矩阵，已验证返回 200）
- `https://assets.api.sennetconsortium.org/{uuid}/secondary_analysis.h5ad`（含细胞类型注释，已验证返回 200）
- `https://assets.api.sennetconsortium.org/{uuid}/metadata.json`

公开数据无需 token，可直接 GET；大文件（数十 MB 到 1 GB 级）按需下载。

全库已发布 `RNAseq [Salmon]` 共 1,023 条，人源 336 条。处理后数据集**不带** `assay_input_entity`，必须沿 `immediate_ancestors` 回溯上游数据集判断检测类型。按“处理后 → 直接上游 → `metadata.assay_input_entity`”逐条回溯后，人源单核分布：

| 器官 | 人源单核处理后 | 供体数 | 年龄范围 | 备注 |
|---|---:|---:|---|---|
| **肺** | **154** | **58** | **0–90 岁** | 成人 27 个（21–90 岁），≥60 岁 17 个，<40 岁 6 个；带 `secondary_analysis.h5ad` |
| 卵巢 | 50 | 6 | 50–65 岁 | 年龄跨度窄 |
| 骨髓 | 8 | 5 | 42–68 岁 | 数量少 |
| 肝 | 3（另 4 条上游未标 assay） | 5 | 37–75 岁 | 数量少 |
| 心 | 0（48 条全为 bulk） | 2 | 43 / 62 岁 | 非单核 |
| 脑、肌肉、肾 | 0 | — | — | 处理后分别为 361、65、12 条，全部为小鼠 |

人源**原始**单核数据存在（肌肉 124、卵巢 88、肺 80、肝 71、心 14、骨髓 5；含 ATACseq 共 382 条），但肌肉与脑没有对应的人源处理后 h5ad，本步不使用。

**主队列取人源肺单核**：提供与 GTEx 组织 bulk、GEO 年龄相关完全不同的细胞分辨率与供体队列；12-29 GTEx 已扩至 50 组织（含肺），因此两者不再靠"组织不重叠"区分，而是靠"单核供体级 / 组织 bulk 级"区分。

**接口口径（已写进 `sennet_fetch.py`）**：

| 用途 | 请求 |
|---|---|
| 查处理后数据集 | `GET https://search.api.sennetconsortium.org/param-search/datasets?dataset_type=RNAseq+[Salmon]&status=Published&origin_samples.organ_hierarchy=Lung` |
| 限定人源 | 追加 `sources.source_type=Human`（或取回后按 `sources[0].source_type` 过滤） |
| 判定单核 | 取 `immediate_ancestors[0].uuid` → `GET https://entity.api.sennetconsortium.org/entities/{uuid}` → `metadata.assay_input_entity == "single nucleus"` |
| 供体年龄 | `sources[0].mapped_metadata.age.value[0]`；供体 ID 用 `sources[0].uuid` |
| 批量聚合 | `POST https://search.api.sennetconsortium.org/entities/search`，term 查询与聚合必须用 `.keyword` 子字段，否则 400 |

注意：`param-search` 命中多时返回 303，重定向目标在**响应体**（预签名 S3 URL），实测 Location 头为空，跟随体中 URL 直接 GET；无结果返回 404，超时返回 504（要拆查询）；单次返回上限 500 条，不能当全库总数。

**2026-12-29 复核实测**：

- Lung 查询实返 266 条：Human 202、上游 `assay_input_entity = single nucleus` 154、其余 48 条为 single cell / bulk；供体 58、成人 27、≥60 岁 17，与上表一致；154/154 均带 `secondary_analysis.h5ad`。
- 示例数据集 `expr.h5ad` / `secondary_analysis.h5ad` HEAD 均 200（57.9 MB / 74.6 MB）；实体回溯 `immediate_ancestors[0].uuid → /entities/{uuid} → metadata.assay_input_entity` 全程可用。

**下载脚本维持原样**：`aging_analysis/download_sennet_snRNAseq.py` 不修改、不重命名、不迁移。实际的队列与下载由 `sennet_fetch.py` 承担，从 `aging_analysis/sennet_data/` 读取已下载 h5ad，缺文件时打印候选 uuid 与资产 URL，由使用者自行下载放入。

## 2. 分析目标与口径（2026-12-29 纠正）

模型输出的是**位点级磷酸化配对概率**，不描述两个基因在同一组织中的表达相关性。因此"概率越高、供体级共表达越强"不是预测准确性的判据，原主指标作废（纠正依据见 §10）。

本步只回答三件事，全部为独立证据，不改 step3 的 `total_score`、门槛和名单：

1. **表达可行性**：预测对的两个基因在肺单核中是否共同检出、在多少供体/细胞类型中共现。这是关系成立的必要前提，用于回答"模型预测的关系有没有表达基础"。
2. **相对共表达一致性**：预测对相对于表达水平匹配的随机配对，是否更常呈共表达或共定位。只报告相对富集与效应量，不把绝对共表达支持率当作验证率。
3. **已知关系排序校准**：以文献 A/B 类为正例、D 类与匹配背景为对照，检验预测概率能否把有文献支持的关系排在前面。这是转录组层能回答的预测准确性近似。

供体级共表达仍计算并保留（`r`、`r_adj`），作为相对富集与对照的输入及混杂诊断，不再单独作为"预测一致性"主指标。

细胞类型层（`secondary_analysis.h5ad` 的 obs 细胞类型列，字段名读取时探测）作为增量结果，用于共现与共定位统计。年龄分层（21–90 岁）仅作探索，不做衰老结论。位点级预测准确性由 KSEA 承担，不由表达相关性承担。

## 3. 队列与样本规则

- 纳入：`dataset_type = RNAseq [Salmon]`、`status = Published`、`sources.source_type = Human`、`origin_samples.organ_hierarchy = Lung`、直接上游 `assay_input_entity = single nucleus`。
- 去重：同一供体多个数据集（多区域/技术重复）按供体聚合，记录 `n_datasets`；不把同一供体的多个数据集当独立样本。
- 年龄：主分析只用成人（≥18 岁，27 个供体）；全年龄（58 个供体）结果单独一列，不作主结论。
- 规模控制：按供体各取 1 个数据集，避免一次拉取数十 GB。依赖：`h5py`、`pandas`、`numpy`（实际用 h5py 直读 h5ad，未安装 anndata，不自行安装新依赖）。

## 4. 脚本结构（已落地 + 待修订）

### 4.1 `aging_analysis/sennet_fetch.py`（队列与下载）

`fetch_datasets()`、`ancestor_meta()`、`asset_head()`、`build_cohort()`、`pick_downloads()`、`download()`：构建 202 条人源肺处理后 → 单核 154 / 供体 58 / 成人 27 的队列，断点续传下载 `expr.h5ad`。主流程不变，按需下载注释文件。

### 4.2 `aging_analysis/aging_analysis_step4_sennet_prepare.py`（数据准备）

`read_symbols()`、`build_ens_map()`、`pseudobulk()`、`main()`：h5py 直读 h5ad 的 CSR/CSC 编码与两种 var 布局，跨数据集补全 ENSG→symbol 映射，输出供体级伪 bulk（log1p CPM）与缓存。主流程不变；启用细胞类型层时补 `secondary_analysis.h5ad` 读取与供体×细胞类型矩阵输出。

### 4.3 `aging_analysis/aging_analysis_step4_sennet_analysis.py`（主分析，待按 §5–§7 修订）

| 函数 | 现状 | 修订 |
|---|---|---|
| `load_matrix()`、`load_cohort()`、`load_predictions()` | 读缓存、队列、预测 | 不变 |
| `pair_stats()` | 供体级 `r`、`r_adj`、BH-FDR | 新增共同检出供体数、检出率、细胞类型共现数 |
| `residualize()` | 回归掉 log(总计数) 与年龄 | 保留；启用细胞类型层时可选加细胞类型组成主成分 |
| `main()` | 覆盖、供体级共表达、概率分箱一致性、step3 补列、报告 | 将"概率分箱 → 支持率/|r| 单调性"降为诊断表；新增三项主指标 |
| 新增 `build_matched_background()` | — | 按两基因表达水平与检出率匹配生成随机配对，计算相对富集与置换 p |
| 新增 `calibration_against_literature()` | — | 用文献等级表做正例/对照排序检验（AUROC、分档富集） |
| `write_outputs()` | 落盘 CSV 与报告 | 增补上述指标的输出表与解读口径 |

## 5. 指标定义（修订后）

1. **表达可行性**：某基因在供体中表达 >0 的比例为检出率；一对关系共同检出的供体比例、共现细胞类型数为可行性指标。按概率分档检查高概率对是否不因表达缺失而不可评估。
2. **混杂校正后的供体级 r**：对 log1p CPM 回归掉 log(总计数) 与年龄后，在供体间计算 Pearson 的残差相关 `r_adj`；BH-FDR。原始 `r` 与 `r_adj` 均保留，仅作相对比较与诊断，不作绝对验证率。
3. **相对共表达富集**：预测对 vs 表达水平与检出率匹配的随机配对，比较 `r` 与 `r_adj` 分布差，给出效应量与置换检验 p。
4. **已知关系排序校准**：以 `docs/geo_step3_核心关系文献复核.md` 的 A/B 类为正例、D 类与匹配背景为对照，检验 `probability` 对"是否已知关系"的排序能力（AUROC / 富集倍数），分档报告。
5. **诊断表（非主指标）**：原 probability 分箱的支持率与 `|r|` 单调性表保留作记录，不再据此下预测准确性结论。

## 6. 输出（`aging_analysis/step4_results/`）

| 文件 | 内容 |
|---|---|
| `sennet_cohort.csv` | 数据集 → 供体、年龄、性别、器官、上游 assay、h5ad 是否存在、文件大小 |
| `sennet_gene_coverage.csv` | 基因、检出供体数、检出率、细胞类型数、平均表达 |
| `sennet_pair_coexpression.csv` | 关系、n_donors、共同检出数、r_median、r_adj_median、p_adj_median、n_celltypes、best_celltype |
| `sennet_matched_background.csv`（新增） | 表达水平匹配背景的富集效应量、置换 p |
| `sennet_prediction_calibration.csv` | 保留为诊断表：probability 分箱 → 可评估对数、支持率、r 中位数 |
| `sennet_literature_calibration.csv`（新增） | 文献等级正例/对照的排序指标（AUROC、分档富集） |
| `sennet_step3_check.csv` | step3 严格名单 60 / 核心层 22 行的 SenNet 补列，只加列不改 step3 文件 |
| `step4_report.md` | 计数摘要 + 三项主指标 + 诊断表 |
| `logs/step4_*.log` | 控制台与文件双写，带时间戳 |

## 7. 实施步骤（按优先级）

1. **P0 口径修正**：已完成（2026-12-31）。`step4_report.md` 按 §2、§5 重写为「表达可行性 / 混杂校正共表达（诊断）/ 相对富集 / 排序校准 / 诊断表 / 核心关系记录 / 口径」七节，措辞统一为「有/无表达层支持」。
2. **P1 表达可行性**：已完成。`sennet_pair_coexpression.csv` 增列 `detect_rate_kinase`、`detect_rate_substrate`、`detect_rate_pair`，新增 `sennet_feasibility_by_bin.csv`（按概率箱的可评估率、共同检出供体中位、共同检出率中位）。
3. **P2 相对富集**：已完成。`build_matched_background()` 按底物检出率×平均表达的十分位分层随机换底物，500 次置换，输出 `sennet_matched_background.csv`（观测值、背景中位与 5/95 分位、效应量、置换 p）。
4. **P3 排序校准**：已完成。`calibration_against_literature()` 以 A/B 类为正例、D 类与随机 500 个其余关系为对照，输出 `sennet_literature_calibration.csv`（AUROC、Mann–Whitney p、按 probability 区间的 A/B 占比）。
5. **P4 可选**：细胞类型层与共定位仍未做——需再下载 27 份 `secondary_analysis.h5ad`（约 2 GB）并探测 obs 细胞类型列；本轮可行性指标因此不含细胞类型共现数。

## 8. 风险与暂缓

- **数据规模**：单个 `expr.h5ad` 50 MB–700 MB，全量 154 个数据集会到数十 GB；按 §3 的每供体 1 个数据集控制，不整库下载。
- **依赖**：h5py 直读，不安装新依赖。
- **注释字段**：`secondary_analysis.h5ad` 的细胞类型列名未核实，读取时探测常见列名（`cell_type`、`celltype`、`annotation`），探测失败只跳过细胞类型层，不影响供体级主分析。
- **供体年龄**：0–90 岁跨度大，主分析限成人 27 个供体；全年龄结果仅作补充。
- **不做的事**：不评估磷酸化与衰老的关联、不并入 step3 分数、不修改 step1–3 任何文件、不重跑 step3；KSEA 仍是独立任务，不在本步实现。

## 9. 实施记录与首轮实测（2026-12-29）

### 9.1 落地脚本

| 文件 | 状态 | 说明 |
|---|---|---|
| `aging_analysis/sennet_fetch.py` | 新建 | 队列构建（202 条人源肺 Salmon → 单核 154 / 供体 58 / 成人 27）+ h5ad 下载（断点续传、本地日志）；未改动 `download_sennet_snRNAseq.py` |
| `aging_analysis/aging_analysis_step4_sennet_prepare.py` | 新建 | h5py 直读 h5ad → 供体级伪 bulk（CPM）；环境无 anndata，未安装新依赖 |
| `aging_analysis/aging_analysis_step4_sennet_analysis.py` | 新建 | 覆盖、供体级共表达、概率分箱、step3 补列、报告 |

### 9.2 与原计划的偏差（均为实施中发现的真实问题）

1. **不依赖 anndata**：用 h5py 读 `X`（CSR/CSC 两种编码）、`var`、`obs`，避免新增依赖。
2. **两种 var 布局**：一批数据集 `var/_index` 为带版本号 ENSG、`var/hugo_symbol` 为 categorical codes；另一批 `var` 索引属性指向 `ensembl_id`、`hugo` 存在 `categories/codes` 子组。两种都需解析。
3. **基因符号必须跨数据集补全**：首批直接取 `hugo_symbol` 时大量为缺失（-1），导致 60 条 step3 严格对只有 28 条可评估；改为先扫全部数据集的 ENSG→symbol 建全局映射，再解析，60 条全部可评估，基因数 63,559。
4. **新增混杂校正**：原始供体级共表达受文库深度与供体年龄强烈驱动，补充"对 log(总计数) 与年龄回归后的残差"一列（`r_adj` / `support_adj`），否则支持率会被系统性高估。

### 9.3 首轮实测数值（`aging_analysis/step4_results/`）

- 队列：27 份成人肺单核 `expr.h5ad`（21–90 岁，中位 70），细胞数中位 12,994；单供体仅取 1 个数据集。
- 表达覆盖：63,559 个基因，≥90% 供体检出 17,777、≥50% 31,529；预测样本中 26.4% 的行因 EPSD 缺 gene_symbol 无法映射基因，属数据覆盖缺口。
- 供体级共表达（诊断）：prob≥0.5 的 38,818 对支持率 **71.3%**、反向 0.8%、r 中位 0.650；**扣除深度与年龄后支持率降到 5.0%、r 中位 0.366**——原始高支持率主要来自技术/年龄混杂。
- 概率分箱（诊断）：Spearman(probability, |r|) = **0.031**（校正后 0.026），最高箱 0.744 / 最低箱 0.664；该数值只说明共表达强度不适合作为概率校准指标，不用于判断预测准确性。
- 文献等级对照：A/B 类 7 个关系 r 中位 0.782（校正 0.197）、D 类 6 个 0.595（校正 −0.111）；校正后方向正确，是这层唯一有信息量的弱信号，待扩大关系数并加背景对照确认。13 个核心关系中 10 个 r>0.5 且 FDR 显著，3 个表达层无支持，保留为表达层记录。
- 产物：`sennet_cohort.csv`、`sennet_gene_coverage.csv`、`sennet_pair_coexpression.csv`（56 MB，已 gitignore）、`sennet_prediction_calibration.csv`、`sennet_relation_summary.csv`、`sennet_step3_check.csv`（60/60 有 SenNet r）、`step4_report.md`、`logs/`；h5ad 缓存 9 GB 在 `sennet_data/`（已 gitignore）。

### 9.4 未做与后续

- **细胞类型层（P4）未做**：需再下 27 份 `secondary_analysis.h5ad`（约 2 GB）并探测 obs 细胞类型列，属可选增量。
- 单供体多数据集（同一供体 2–3 个区域）未合并，仍按"每供体 1 个数据集"，与计划一致。
- KSEA 仍为独立任务（`docs/ksea_analysis_修正计划.md`），未在本步实现。

### 9.5 第二轮（2026-12-31，按 §5–§7 纠正口径重跑）

- 表达可行性：391,374 对进入评估，385,536 对（98.5%）在 ≥10 个供体共同检出；但伪 bulk 把「任一细胞检出」放大成「整份样本检出」，检出率饱和（共同检出供体中位 27/27、检出率中位 1.000，各概率箱一致），可行性指标在伪 bulk 上区分度有限，只作前提性检查。
- 混杂校正共表达（诊断）：prob≥0.5 的 38,818 对支持 71.3%、r 中位 0.650；扣除深度与年龄后 5.0%、0.366，与首轮一致。
- 相对富集：prob≥0.5 中 21,238 对可评估，vs 表达层匹配背景（500 次置换）r 0.772 vs 0.745（+0.027，p=0.002）、r_adj 0.366 vs 0.319（+0.047，p=0.002）、支持率 0.737 vs 0.715（+0.023，p=0.002）——方向一致、置换显著，但效应量小，只算弱相对证据。
- 排序校准：A/B vs D 的 AUROC 0.833（p=0.026，7 vs 6），A/B vs 其余关系 0.985（p=1.3e-10，7 vs 500）；7 个正例中有 4 个落在 prob>0.99。正例过少，只作方向性参考。
- 新增输出：`sennet_feasibility_by_bin.csv`、`sennet_matched_background.csv`、`sennet_literature_calibration.csv`；`sennet_pair_coexpression.csv` 增 3 列检出率；`step4_report.md` 按新口径重写。
- 诊断表（非主指标）：Spearman(probability, |r|) = 0.031（校正 0.026），保留记录。

## 10. 结论纠正对照与各层分工（2026-12-29）

| 首轮读数/旧结论 | 纠正后解读 |
|---|---|
| 把"概率越高、共表达越强"当作预测准确性主指标 | 指标错配：模型预测位点级磷酸化关系，不预测基因表达相关性；该主指标作废，改按 §5 三项指标 |
| 高概率对支持率 71.3% → 校正后 5.0% | 伪 bulk 共表达被文库深度与年龄主导，只作混杂诊断 |
| 概率与共表达强度相关性 0.031 | 不是"预测准确性未获支持"，而是该指标不适合校准概率 |
| 有文献支持一组校正后 0.197、无证据一组 −0.111 | 方向正确，作为弱信号保留，需背景对照与排序检验确认 |
| 核心 13 个关系中 10 个正向、3 个未达标 | 措辞统一为"有/无表达层支持"，不用"成立/不成立" |

| 层 | 回答的问题 | 是否并入评分 |
|---|---|---|
| Step3（GEO 年龄相关） | 年龄语境下激酶与底物表达是否同向变化 | 主评分 |
| GTEx（50 组织） | 正常组织中是否本就共表达 | 否，独立证据列 |
| Step4（SenNet 肺单核） | 预测对在单细胞层面是否有表达基础与相对一致性 | 否，独立证据列 |
| KSEA（已知位点库） | 预测位点是否复现已知激酶–底物关系 | 否，独立诊断 |

**不改与暂缓**：不重跑 step1–3，不并入 step3 评分，不改动下载原型脚本，不安装新依赖，不重下已缓存的 h5ad。

## 11. 扩展层语境覆盖补充运行（2026-12-31 已完成）

- **背景**：step4 的关系级摘要（`sennet_relation_summary.csv`）按模型预测对的（规范激酶, 底物基因）生成；扩展层的观测已知关系边（18,737 条，见 `docs/site_expansion_network_plan.md` §3.5）约 6,800 条不在其中，SenNet 边覆盖率仅 64.2%。
- **做法**：`aging_analysis/aging_analysis_step4_sennet_extension.py` 读 `network/results/extension_edges.csv.gz`，跳过 `FAMILY_*`、ortholog 边与旧摘要已覆盖的关系，复用 analysis 的 `load_matrix` / `residualize` / `pair_stats` / `bh`，按同一口径算位点级 r、r_adj、support，再按关系取位点中位。
- **结果**：非家族人源关系 7,923 个，待补充 1,214 个关系 / 945 个位点（激酶或底物不在表达矩阵中的已剔除）→ `step4_results/sennet_relation_summary_ext.csv` 574 个关系（556 个拿到 r），r 中位 0.617、r_adj 中位 0.288、支持率中位 1.00。
- **覆盖提升**：关系级 84.7%（6,709/7,923）→ **91.9%**（7,283/7,923）；按 18,737 条全边口径 64.2% → **69.0%**（非核心边 0.549、核心重合边 0.770）。剩余缺口主要是底物基因不在肺单核表达矩阵内、以及同供体仅取 1 个数据集。
- **文献等级**：补充文件 `lit` 列统一为 `na`——文献等级只来自人工复核名单，不随补充运行扩大；ortholog 边不继承 SenNet 与文献等级。
- **接入（已完成）**：`network/build_extension_layer.py` 的 `sennet_evidence()` 合并主摘要与补充关系（同一关系以主摘要为准），`extension_summary.json` 的 `sennet_edge_coverage` 已由 0.6422 更新为 **0.6899**。
