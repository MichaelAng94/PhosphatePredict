# aging_analysis_step2_geo.py 修改计划与运行记录

> 对象：`aging_analysis/geo/aging_analysis_step2_geo.py`
> 目标：多 GEO 数据集「基因表达 ~ 年龄」Spearman 相关，输出 `aging_analysis/geo/data/{GSE}_age_correlation.csv`、`_age_info.csv`，供 `aging_comprehensive_analysis.py` 整合评分。
> 更新：2026-12-24（首次全清单跑完）。

## 1. 当前状态

- 命令：`python aging_analysis/geo/aging_analysis_step2_geo.py`（默认读 `geo_priority_ids.txt`，21 个 ID；亦可 `--gse` / `--ids-file` / `--list`）。
- 结果：**19 completed / 2 failed**。日志 `aging_analysis/geo/logs/geo_step2_20261224_152311.log`，清单 `data/geo_step2_manifest.csv`。
- GSE5086 与上一轮单跑基线一致（81 样本、22880 基因、239 显著），说明多平台改造未影响单平台路径。

| 数据集 | 状态 | 通道 | 样本(有效) | 分组 | 基因/探针 | FDR<0.05 | 层级 |
|---|---|---|---|---|---|---|---|
| GSE5086 | completed | soft | 81 | 1 | 22880 | 239 | 基因 |
| GSE164471 | completed | suppl | 53 | 1 | 12450 | 16 | 基因 |
| GSE58137 | completed | soft | 359 | 2 | 30075 | 95 | 基因（GPL6947 253 + GPL10558 106） |
| GSE18876 | completed | soft | 98 | 1 | 22011 | 51 | **探针**（GPL5175） |
| GSE61260 | **failed** | soft | — | — | — | — | — |
| GSE193141 | completed | suppl | 159 | 1 | 14391 | 3383 | 基因 |
| GSE65219 | completed | soft | 176 | 1 | 47322 | 12540 | **探针**（GPL15988） |
| GSE71620 | completed | soft | 420 | 1 | 33297 | 10661 | **探针**（GPL11532） |
| GSE96749 | completed | soft | 73 | 1 | 19807 | 2 | **探针**（GPL23191） |
| GSE107037 | completed | soft | 33 | 1 | 22880 | 0 | 基因 |
| GSE96750 | completed | soft | 57 | 1 | 19807 | 1 | **探针**（GPL23191） |
| GSE47881 | completed | soft | 89→45 | 1 | 22880 | 2116 | 基因（仅训练前基线） |
| GSE25941 | completed | soft | 36 | 1 | 22880 | 1588 | 基因（Young/Old 二值） |
| GSE69832 | completed | soft | 43 | 1 | 15479 | 362 | **探针**（GPL6244） |
| GSE141255 | **failed** | soft | — | — | — | — | — |
| GSE182338 | completed | suppl | 120→95 | 2 | 24122 | 0 | 基因（LEP/MEP，供体级聚合） |
| GSE136344 | completed | soft | 30 | 1 | 15940 | 155 | **探针**（GPL5175） |
| GSE38718 | completed | soft | 22 | 1 | 22880 | 1272 | 基因（young/old 二值） |
| GSE1428 | completed | soft | 22 | 1 | 13237 | 20 | 基因（young/older 二值） |
| GSE674 | completed | soft | 30 | 2 | 24435 | 1 | 基因（GPL96/GPL97 各 15） |
| GSE28422 | completed | soft | 110→54 | 1 | 22880 | 2306 | 基因（训练前基线 + 二值） |

- **2026-12-24 弃用决策**：GSE96749 / GSE96750（GPL23191 无基因注释、FDR 后仅 2/1 个显著），已从 `geo_priority_ids.txt` 移除（清单现为 19 个），既有结果文件保留未删。
- GSE61260 / GSE141255 两个 failed 的补充矩阵接入代码已就绪（见 §4），待下载后重跑。

结果解读（基因级 12 个数据集，2026-12-24 全量跑）：

- 跨数据集一致性是主要正面信号：582 个基因在 ≥3 个数据集 FDR<0.05，其中 457 个（79%）方向完全一致。TGFBR3、MGST1 在可显著的全部 6 个数据集一致上调；CDKN2B（p15）5 个数据集一致上调，属经典衰老标志基因，相当于对管线做了生物学层面的阳性对照。
- 成对 Jaccard 最高为 GSE25941×GSE28422 = 0.243（脑×脑、同为二值年龄）；脑-脑对普遍高于跨组织对，组织信号清晰。
- 已知衰老基因：CDKN1A 在 4 个数据集显著上调；MT1X/MT1F/MT1H 在全部数据集 r>0、仅 GSE38718 达显著（金属硫蛋白在脑中随年龄上调）；PLAG1 在 6 个数据集显著上调（GSE193141 中反向，唯一例外）。
- 0 显著均可解释，非代码问题：GSE107037（33 样本功效不足）、GSE182338（供体聚合后每组 47/48 例、12061 基因 FDR 苛刻；p<0.05 有 1401 个，信号存在但过不了校正）、GSE674（每平台仅 15 样本）。
- 口径注意：二值年龄数据集（GSE25941/38718/28422/1428）的 |r| 系极端组对比，偏大，与连续年龄数据集的 r 不可直接比大小。
- GSE193141（159 样本 RNA-seq，甲基化时钟关联研究）3383/14391 = 23.5% 显著，与脑/肌肉数据集交集 207–345 个，信号真实而非纯噪声；其组织字段为空，下游整合时按"组织未知"处理。

## 2. 待解决问题

按处理顺序排列，前 4 项只影响部分数据集，第 5 项影响下游整合。

1. ~~**GSE65219 只需补一个列名**~~ 【已改代码，待重跑】`GENE_SYMBOL_COLUMNS` 已补 `GENE SYMBOL`。
2. ~~**Affymetrix Gene/Exon 芯片无 `Gene Symbol` 列**~~ 【已改代码，待重跑】新增 `_gene_assignment_symbol` 解析（首 assignment 的第二段），`build_probe_symbol_map` 已接入。
3. ~~**GSE96749 / GSE96750 平台无基因注释**~~ 【已弃用】2026-12-24 决策，见 §1。
4. ~~**GSE61260 / GSE141255 的 SOFT 不含样本表达表**~~ 【已改代码，待下载+重跑】两项已入 `SUPPL_DATASETS`（`GSE61260_datLiverNormalizedExpr.csv.gz` / `GSE141255_normalized_data.txt.gz`，后者为 TSV）；`auto` 关联模式 + 行 ID reporter 兜底已实现。两平台内嵌注释均无符号列（GPL11532 12 列、GPL10904 3 列），基因符号依赖矩阵自带注释列或 mygene reporter 映射，跑后确认。
5. **`aging_comprehensive_analysis.py` 仍未适配**【未动，step2 收口后处理】：仍用旧预测列名、`load_geo_age_results` 默认读 `aging_analysis/geo/results` 而非 `data`、`build_platform_map` 未调用；且旧函数只保留 gene/correlation/p/fdr，会丢掉 `tissue`（现用其中区分平台/细胞类型），多分组结果会互相覆盖。接 comprehensive 前必须先改这里。

另需注意的数据口径（不影响运行，但影响解读）：

- 7 个数据集当前是**探针级**结果（上表加粗行），文件名仍是 `_age_correlation.csv`，下游按基因符号匹配时这些数据集贡献为 0（`gene_mapped=False`）。
- GSE182338 的 120 个 GSM 只关联上 95 个供体×细胞类型列（MEP 47 / LEP 48），25 个样本因列名批次格式未命中，FDR 后 0 显著。
- GSE107037（33 样本）与 GSE182338 的 FDR<0.05 为 0，属样本量不足/信号弱，不是代码问题。

## 3. 数据与下载

- 下载脚本：`aging_analysis/geo/download_geo_datasets.py`，支持 `--gse` 与 `--ids-file`，已有缓存直接复用，只产出数据 + 清单 + 日志，不触发分析。
- 2026-12-23 按 `geo_priority_ids.txt` 批量下载 **21/21 成功**，约 6 分钟、778 MB，清单 `data/geo_download_manifest.csv`，日志 `logs/geo_download_20261223_115706.log`。
- 下载只需用 `https://ftp.ncbi.nlm.nih.gov/geo/series/<前缀>/<GSE>/soft/<GSE>_family.soft.gz`，前缀为去掉末三位的编号（GSE5086 → `GSE5nnn`）。

RNA-seq 三个系列的补充 counts 文件（`data/<GSE>_suppl/`，均已 gzip 校验，记录见 `data/geo_suppl_download.csv`）：

| 数据集 | 文件 | 大小 | 维度 |
|---|---|---|---|
| GSE164471 | `GESTALT_Muscle_ENSG_counts_annotated.csv.gz` | 5.4 MB | 53 样本 + 10 注释列 |
| GSE164471 | `GESTALT_Muscle_ENST_TPM_annotated.csv.gz` | 40.0 MB | 53 样本 + 24 注释列（备用，未入分析） |
| GSE193141 | `rna_counts_011622.csv.gz` | 7.0 MB | `Geneid,GeneSymbol` + 159 样本 |
| GSE182338 | `LEP_MEP_raw_counts_matrix.csv.gz` | 4.0 MB | 120 样本（首列空表头） |

- `GSE*_RAW.tar` 一律不下（GSE164471 为 14 GB 原始测序）。
- 三个系列年龄字段 100% 完整；GSE182338 实为 48 名供体、120 样本（LEP 61 / MEP 59），已按 供体×细胞类型 聚合。

## 4. 已完成修复

| 日期 | 问题 | 处理 |
|---|---|---|
| 12-22 | `WORK_DIR` 硬编码到废弃路径、模块级 `mkdir` | 改为 `PROJECT_ROOT` 派生，目录在 `main()` 建 |
| 12-22 | 多基因探针按 `;` 切分产出 `ABC /// DEF` | 正则同时切 `///`、`;`、`---`，取首个非空 |
| 12-22 | GSE8479 只有探针级 | 补基因级输出，另存 `_probe_level.csv` |
| 12-22 | 年龄解析取首个数字、无范围校验 | 支持小数/`Age(yrs.)` 等格式，回退 characteristics → source_name → title，校验 0–120，分类标签二值编码 |
| 12-22 | 只有控制台日志 | 增加 `logs/geo_step2_*.log` 文件日志 |
| 12-23 | 三个数据集硬编码 | 改为配置驱动，soft / suppl 双通道，默认读 `geo_priority_ids.txt` |
| 12-24 | 21/21 `AttributeError: 'GSM' object has no attribute 'gsm'` | 1 行修复 `gsm.gsm` → `gsm.name`（日志 `104344` 验证通过） |
| 12-24 | 双平台混算（GSE58137、GSE674） | 按 GSM 平台拆分矩阵与注释，组名带平台后缀，FDR 按平台 |
| 12-24 | RNA-seq 未过滤低表达 | CPM≥1 于过半样本的基因保留后再 log2 |
| 12-24 | GSE182338 同供体多细胞类型重复 | 供体×细胞类型聚合，每组 10 样本门槛 |
| 12-24 | GSE674 年龄在 source_name、GSE1428 在 description 标签 | 已纳入兜底链，两组均解析成功 |
| 12-24 | GPL15988 符号列名 `GENE SYMBOL` 不在候选列表 | `GENE_SYMBOL_COLUMNS` 补该列名，GSE65219 待重跑转基因级 |
| 12-24 | 4 个 Agilent 平台（GPL5175/11532/6244）无符号列、只有 `gene_assignment` | 新增 `_gene_assignment_symbol`（取首 assignment 第二段，`///` 分隔、`---` 缺失），`build_probe_symbol_map` 接入 |
| 12-24 | GSE61260/GSE141255 SOFT 无样本表达表（`KeyError: 'ID_REF'`） | 两项入 `SUPPL_DATASETS`（auto 关联：title 全文→唯一 token→附件名→GSM 编号；`sep` 支持 TSV；矩阵注释列自动识别；行 ID reporter→symbol 走 mygene，缓存 `data/reporter_to_symbol_map.csv`） |
| 12-24 | suppl 矩阵无统一下载入口 | 新增 `download_geo_suppl.py`（5 个系列级矩阵，幂等跳过已存在，存 `data/{GSE}_suppl/`） |
| 12-24 | GSE96749/GSE96750 无注释且年龄信号弱 | 弃用决策，已从 `geo_priority_ids.txt` 移除 |

以上代码改动均已 `py_compile` + 合成数据干跑验证（T1–T7 共 23 项断言全过，无 GEOparse 环境下跑通）。

## 5. 尚未下载的候选数据集

已纳入清单并跑过的 21 个见第 1 节；以下按价值分层，编号均已对过 GEO Series 页面。

- **疾病/特殊设计（需分层后才能用）**：GSE33000（DLPFC 624，AD/HD 混合，双色芯片）、GSE15745（小脑+前额叶 320，跨平台）、GSE104687（前额叶 376，50 岁以上为主，含 TBI）、GSE94496（单核细胞 208，LPS 多条件）、GSE227812（血液 221，应激前后重复）、GSE343072（骨骼肌 69，CAGE-seq）、GSE20142（全血 1240，乳糜泻）、GSE282079（小脑分选细胞 318，神经退行病）、GSE50811（HUVEC 6，体外）。
- **不推荐作衰老队列**：GSE24335（肥胖/NASH）、GSE9103（训练前后）、GSE48350（与 GSE11882 供体重叠且混 AD）。
- **单细胞/体外（仅伪批量或机制参照）**：GSE81547（胰腺 2544 细胞）、GSE104379（骨髓 HSC 650 细胞 9 供体）、GSE45287、GSE35570、GSE33811、GSE56036（后者为复制衰老，不用于供体年龄验证）。

## 6. 下一步

1. WSL 下载两个新矩阵：`python aging_analysis/geo/download_geo_suppl.py --gse GSE61260 --gse GSE141255`
2. WSL 定向重跑 7 个受影响数据集：`python aging_analysis/geo/aging_analysis_step2_geo.py --gse GSE65219 --gse GSE18876 --gse GSE136344 --gse GSE71620 --gse GSE69832 --gse GSE61260 --gse GSE141255`
   （列名修复 1 个 + gene_assignment 解析 4 个 + 新 suppl 2 个；GSE61260/GSE141255 的基因符号映射依赖矩阵注释列或 mygene reporter，看日志 `reporter 映射 N / M 行` 确认）
3. 全量验证：预期 19 个数据集里 17 个确认基因级 + 2 个待确认；GSE5086 重跑须仍为 1 组 22880 基因 239 FDR。
4. 改 `aging_comprehensive_analysis.py`（路径、列名、tissue 分组），再接评分。
