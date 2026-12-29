# aging_analysis_step4_sennet_analysis.py 修改计划

> 对象：`aging_analysis/aging_analysis_step4_sennet_analysis.py`（待建）及 `aging_analysis/aging_analysis_step4_sennet_prepare.py`（待建）。
> 目标：用 SenNet 人源单核 RNA-seq 独立评估模型预测的激酶–底物关系——表达覆盖、供体级共表达一致性、预测概率与关系支持度的对应关系。不并入 step3 评分，不重跑 step1–3。
> 上游：`prediction/kinase_substrate_predictions.csv`、`origin_data/mapping_epsd_to_gene.csv`、`aging_analysis/step3_results/{high_confidence_aging_pairs,high_confidence_strict}.csv`（仅作对照名单）。
> 状态：2026-12-29 数据可行性复核通过（肺单核 154/58/27 实测一致，见 §1 复核记录）；分析代码未生成。

## 1. 数据可行性（2026-12-28 核实）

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

**主队列取人源肺单核**：肺未纳入 step1 的 GTEx 输入（血、脑、乳腺、肠），与 GEO 已有组织也不重叠，是真正独立的一层。

**接口口径（写进脚本）**：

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
- 上述即主队列（人源肺单核）的完整独立复核，§2/§4 可按此口径直接实施。

**下载脚本维持原样**：`aging_analysis/download_sennet_snRNAseq.py` 不修改、不重命名、不迁移，下载职责仍留在该脚本内。它当前用的是不存在的 `/search?tissue=&assay_type=&species=`，只打印 Globus 信息、不落盘矩阵，且不区分原始与处理后类型——这是已知现状，step4 不依赖它产出矩阵：step4 直接从 `aging_analysis/sennet_data/` 读取已下载的 h5ad，缺文件时只打印候选 uuid 与资产 URL，由使用者自行下载放入。若后续要修该脚本，另立任务，不在本计划范围。

## 2. 分析目标与口径

围绕“预测准不准、预测的激酶–底物关系站不站得住”设计三件事，全部为独立证据，不改 step3 的 `total_score`、门槛和名单：

1. **表达覆盖**：预测对的两个基因在该组织单核数据中是否检出、在多少供体/细胞类型中检出。用于回答“模型预测的关系有没有表达基础”。
2. **供体级共表达**：同一供体内激酶与底物基因表达是否正相关。先用 `expr.h5ad` 按 供体×细胞类型 做伪 bulk 聚合，再在供体间计算相关，避免细胞数不等造成伪相关；成人 27 个供体为主要统计量（n≥20 才报告 p 值）。
3. **预测一致性**：按预测 `probability` 分层，比较高概率对与低概率对的共表达支持率与 r 中位数，检验“模型分数越高、表达层面越一致”。这是评估预测准确性的主指标。

细胞类型层（`secondary_analysis.h5ad` 的 obs 细胞类型列，字段名读取时探测）作为次要结果，只输出细胞类型特异的 r 与检出率，不参与主统计。

年龄分层（21–90 岁）仅作探索：按年龄中位数分两组比较共表达强度，不做衰老结论。

## 3. 队列与样本规则

- 纳入：`dataset_type = RNAseq [Salmon]`、`status = Published`、`sources.source_type = Human`、`origin_samples.organ_hierarchy = Lung`、直接上游 `assay_input_entity = single nucleus`。
- 去重：同一供体多个数据集（多区域/技术重复）按供体聚合，记录 `n_datasets`；不把同一供体的多个数据集当独立样本。
- 年龄：主分析只用成人（≥18 岁，27 个供体）；全年龄（58 个供体）结果单独一列，不作主结论。
- 规模控制：先跑 3–5 个数据集验证读取与字段；正式运行按供体各取 1 个数据集，避免一次拉取数十 GB。依赖：`h5py`/`anndata`、`pandas`、`numpy`（不自行安装，缺失即报错提示）。

## 4. 脚本结构

### 4.1 `aging_analysis/aging_analysis_step4_sennet_prepare.py`（数据准备）

职责：读 h5ad → 供体×细胞类型 伪 bulk → 缓存。

| 函数 | 作用 |
|---|---|
| `load_cohort()` | 读 `sennet_data/` 下的 h5ad，按文件名/`metadata.json` 取 uuid，回溯元数据填 donor/age/sex/细胞类型 |
| `detect_var_space(adata)` | 探测 `var_names` 是 Ensembl 还是 symbol，输出基因名映射方式 |
| `pseudobulk(adata)` | 按 供体×细胞类型 求和/平均，输出 供体 × 基因 矩阵与 供体×细胞类型×基因 矩阵 |
| `write_cache()` | 写 `sennet_expression_matrix.csv`、`sennet_celltype_matrix.csv`、`sennet_cohort.csv` |

### 4.2 `aging_analysis/aging_analysis_step4_sennet_analysis.py`（主分析）

职责：读缓存 + 预测 + 映射 + step3 名单 → 计算 → 报告。

| 函数 | 作用 |
|---|---|
| `load_predictions()` | 读 `prediction/kinase_substrate_predictions.csv`（`kinase, site, probability`），按 `^(EP\d+)_([STY])(\d+)$` 校验位点 |
| `map_substrate()` | `site` 的 EPSD 前缀 → `origin_data/mapping_epsd_to_gene.csv` 的 `gene_symbol`；激酶名走 `KinaseNamer.canonical()` |
| `coverage_stats()` | 激酶/底物在多少供体、多少细胞类型中检出（表达 >0 且达到最低计数阈值） |
| `pair_coexpression()` | 供体级 Pearson（成人 n≥20）、BH-FDR；同时输出细胞类型层结果 |
| `calibration()` | 按 probability 分箱（或三分位）比较共表达支持率与 r 中位数，输出单调性检验 |
| `attach_step3()` | 给 step3 严格名单 60 条 / 核心层 22 行补 SenNet 值（只加列，不改 step3 文件） |
| `write_outputs()` | 落盘结果与报告 |

## 5. 指标定义

- **检出率**：某基因在供体中表达 >0 的比例；细胞类型层同定义。
- **共表达 r**：同一供体内 激酶–底物 的 Pearson r；供体级 r 的中位数为关系级 `r_sennet`。
- **支持判定**：`r_sennet > 0` 且供体级 `p_adj < 0.05` 的供体占比 ≥ 0.5 记为“共表达支持”；`r_sennet < 0` 且达阈记为“反向”。支持率 = 支持对数 / 可评估对数。
- **预测一致性**：probability 分箱后的支持率序列；Spearman(probability, |r_sennet|) 与组间比较（Mann-Whitney / Fisher）作为主要读数。
- **与文献对照**：`docs/geo_step3_核心关系文献复核.md` 的 A/B 类关系作为正例集合，看其在肺单核中的支持率是否高于其余关系（仅描述，不设“验证通过”门槛）。

## 6. 输出（`aging_analysis/step4_results/`）

| 文件 | 内容 |
|---|---|
| `sennet_cohort.csv` | 数据集 → 供体、年龄、性别、器官、上游 assay、h5ad 是否存在、文件大小 |
| `sennet_gene_coverage.csv` | 基因、检出供体数、检出率、细胞类型数、平均表达 |
| `sennet_pair_coexpression.csv` | kinase、substrate_gene、n_donors、r_median、r_pos_frac、p_adj_median、n_celltypes、best_celltype |
| `sennet_prediction_calibration.csv` | probability 分箱 → 可评估对数、支持率、r 中位数 |
| `sennet_step3_check.csv` | step3 严格名单 60 / 核心层 22 行的 SenNet 补列（`sennet_r`、`n_donors`、`support`、`best_celltype`） |
| `step4_report.md` | 计数摘要 + 预测一致性表 + A/B 类关系对照 |
| `logs/step4_*.log` | 控制台与文件双写，带时间戳 |

## 7. 实施步骤（按优先级）

1. **P0 读通一个数据集**：下载 1 个成人肺单核 `expr.h5ad`，确认 `var_names` 空间、`obs` 字段、基因覆盖数，写 `detect_var_space` 与最小读取示例。
2. **P1 队列与伪 bulk**：`sennet_prepare.py` 跑通 3–5 个供体，产出供体×基因矩阵与 cohort 表。
3. **P2 主分析**：`sennet_analysis.py` 完成覆盖、共表达、预测一致性三块，跑全成人 27 供体。
4. **P3 对照**：补 step3 名单列与 A/B 类文献对照表。
5. **P4 可选**：细胞类型层与年龄分层结果（依赖 `secondary_analysis.h5ad`，数据量大，按需）。

## 8. 风险与暂缓

- **数据规模**：单个 `expr.h5ad` 50 MB–700 MB，全量 154 个数据集会到数十 GB；按 §3 的每供体 1 个数据集控制，不整库下载。
- **依赖**：读取 h5ad 需要 `h5py`/`anndata`；环境未装时脚本直接报错并提示，不自动安装。
- **注释字段**：`secondary_analysis.h5ad` 的细胞类型列名未核实，读取时探测常见列名（`cell_type`、`celltype`、`annotation`），探测失败只跳过细胞类型层，不影响供体级主分析。
- **供体年龄**：0–90 岁跨度大，主分析限成人 27 个供体；全年龄结果仅作补充。
- **不做的事**：不并入 step3 分数、不修改 step1–3 任何文件、不重跑 step3；KSEA 仍是独立任务，不在本步实现。
