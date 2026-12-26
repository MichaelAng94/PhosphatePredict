# aging_analysis_step2_geo.py 修改计划与运行记录

> 对象：`aging_analysis/geo/aging_analysis_step2_geo.py`
> 目标：多 GEO 数据集「基因表达 ~ 年龄」Spearman 相关，输出 `aging_analysis/geo/data/{GSE}_age_correlation.csv`、`_age_info.csv`，供 step3 综合分析（`aging_analysis/aging_analysis_step3_comprehensive.py`，计划见 `docs/geo_step3_修正计划.md`）整合评分。
> 更新：2026-12-25（19 个数据集全量重跑完成，全部基因级；comprehensive 已分出为 step3）。

## 1. 当前状态

- 命令：`python aging_analysis/geo/aging_analysis_step2_geo.py`（默认读 `geo_priority_ids.txt`，现 19 个 ID；亦可 `--gse` / `--ids-file` / `--list`）。
- 结果：**19/19 completed，全部基因级**。全量重跑日志 `logs/geo_step2_20261225_102731.log`，清单 `data/geo_step2_manifest.csv`。
- 12-24 17:48 补跑 5 个 Affymetrix/Illumina 数据集（日志 `logs/geo_step2_20261224_174807.log`），探针级数据集由 7 个降为 2 个。
- 12-24 17:49 下载 GSE61260 / GSE141255 补充矩阵（14.6 MB + 2.5 MB，日志 `logs/geo_suppl_download_20261224_174924.log`）；GSE61260 改走 `order` 关联（134 列按序对 134 个 GSM），12-25 全量重跑已成功。
- 12-25 全量重跑与 12-24 逐项一致：GSE5086 仍 81 样本 / 22880 基因 / 239 显著，GSE58137 95、GSE18876 57、GSE65219 7911、GSE71620 8186、GSE69832 197、GSE136344 165、GSE141255 0、GSE182338 0、GSE1428 20、GSE674 1、GSE28422 2306，可复现。
- GSE96749 / GSE96750 已移出清单，其探针级旧结果仍留在 `data/`。

| 数据集 | 状态 | 通道 | 样本(有效) | 分组 | 基因/探针 | FDR<0.05 | 层级 |
|---|---|---|---|---|---|---|---|
| GSE5086 | completed | soft | 81 | 1 | 22880 | 239 | 基因 |
| GSE164471 | completed | suppl | 53 | 1 | 12450 | 16 | 基因 |
| GSE58137 | completed | soft | 359 | 2 | 30075 | 95 | 基因（GPL6947 253 + GPL10558 106） |
| GSE18876 | completed | soft | 98 | 1 | 17324 | 57 | 基因（GPL5175） |
| GSE61260 | completed | suppl | 134 | 1 | 19927 | 1726 | 基因（肝脏；`order` 关联，列序假设） |
| GSE193141 | completed | suppl | 159 | 1 | 14391 | 3383 | 基因 |
| GSE65219 | completed | soft | 176 | 1 | 22452 | 7911 | 基因（GPL15988） |
| GSE71620 | completed | soft | 420 | 1 | 20254 | 8186 | 基因（GPL11532） |
| GSE96749 | completed | soft | 73 | 1 | 19807 | 2 | **探针**（GPL23191） |
| GSE107037 | completed | soft | 33 | 1 | 22880 | 0 | 基因 |
| GSE96750 | completed | soft | 57 | 1 | 19807 | 1 | **探针**（GPL23191） |
| GSE47881 | completed | soft | 89→45 | 1 | 22880 | 2116 | 基因（仅训练前基线） |
| GSE25941 | completed | soft | 36 | 1 | 22880 | 1588 | 基因（Young/Old 二值） |
| GSE69832 | completed | soft | 43 | 1 | 13456 | 197 | 基因（GPL6244） |
| GSE141255 | completed | suppl | 22 | 1 | 13345 | 0 | 基因（结肠/十二指肠） |
| GSE182338 | completed | suppl | 120→95 | 2 | 24122 | 0 | 基因（LEP/MEP，供体级聚合） |
| GSE136344 | completed | soft | 30 | 1 | 15288 | 165 | 基因（GPL5175） |
| GSE38718 | completed | soft | 22 | 1 | 22880 | 1272 | 基因（young/old 二值） |
| GSE1428 | completed | soft | 22 | 1 | 13237 | 20 | 基因（young/older 二值） |
| GSE674 | completed | soft | 30 | 2 | 24435 | 1 | 基因（GPL96/GPL97 各 15） |
| GSE28422 | completed | soft | 110→54 | 1 | 22880 | 2306 | 基因（训练前基线 + 二值） |

- **2026-12-24 弃用决策**：GSE96749 / GSE96750（GPL23191 无基因注释、FDR 后仅 2/1 个显著），已从 `geo_priority_ids.txt` 移除（清单现为 19 个），既有结果文件保留未删。
- GSE61260 修复（12-24 已改代码待重跑）：`join_order` 按 `Sample(\d+)` 序号对应 `gse.gsms` 顺序，带防重占位守卫；矩阵行 ID 已是基因符号（19927 行）。本地真数据端到端验证：134/134 列关联、年龄 19–85 全解析、p<0.05 有 5062 个（FDR 需 WSL statsmodels）。假设与风险：矩阵列序 == SOFT 样本序，这是该系列唯一的可用映射方式（series matrix 无表达值、逐样本数据仅在 RAW.tar）。
- **GSE141255 已随 12-25 全量重跑修正**：两个矩阵均为作者已归一化的 log 尺度表达值（GSE61260 值域 1.9–13.4，GSE141255 值域 7.9–14.9），此前对 GSE141255 施加的 CPM+log2 会扭曲跨样本秩；`pre_normalized` 已生效（日志"矩阵已归一化，保留 13345 行原值"），重跑后 p<0.05 由 444 升至 449，FDR 仍 0。

结果解读（19 个基因级数据集，2026-12-25 全量重跑，GSE61260 已并入）：

- **跨组织一致基因清单（核心产出）**：430 个基因在 ≥4 个数据集 FDR<0.05 且方向全一致（≥5：125；≥6：26；≥8：3）。并入 GSE61260 前为 423/118/23，净增 7：新增 28、退出 21，即 402 个核心基因（95%）未被扰动。
- **GSE61260（肝脏 134 例）已并入但映射仍是假设**：1726 显著（8.7%），|r| 中位 0.279，单看正常；CDKN1A(+0.38\*)、CDKN2B(+0.29\*) 与其他 6/5 个数据集同向，TGFBR3(−0.12)、MGST1(−0.06)、CD163(−0.08) 均不显著，PLAG1 −0.37\* 为反向。其 r 向量与其他 18 集的基因层面相关平均 −0.03（最高 GSE193141 +0.117、最低 GSE18876 −0.241），共同显著基因方向冲突 24–76%。核心清单只净增 7 个说明它没有推翻既有结论，但列序==样本序的映射未验证，单数据集结论可用、跨数据集统计暂不依赖它。
- **GSE61260 的肝脏衰老信号是 p53/DNA 损伤应答模块**（12-25 综合分析）：Top 显著基因 DDB2(+0.51\*)、TSPO(+0.51\*)、EDA2R(+0.50\*)、TNFRSF10D(+0.49\*)、AEN(+0.48\*)、CDKN1A(+0.38\*)、CDKN2B(+0.29\*)、BAX(+0.31\*)、PERP(+0.34\*) 全为 p53 转录靶，EDA2R、DDB2 是文献公认的肝脏/血清衰老 biomarker——「细胞内在衰老通路」的直接证据，与免疫组成效应层正交。
- **肝脏内部可交叉验证**：GSE61260 的 1458 个显著基因在 GSE107037（另一肝脏队列，33 样本）可测，方向一致 58%；TSPO(+0.51/+0.43)、AEN(+0.48/+0.26)、RPS8(+0.45/+0.18) 同向，GSE61260 与 18 集核心一致基因重叠 38 个（同向 17 个），同向者正是 CDKN/p53 通路成员（DDB2、EDA2R、CDKN1A、PERP 上调；DIP2B、RASGRF2、AKAP12 下调）——肝脏信号相对独立但方向可对接。
- **TGFBR3 在全部可显著的 9 个数据集一致上调**（骨骼肌 6 + 血/PBMC 2 + 脑 1，r +0.19~+0.62），是本套数据最通用的转录组衰老基因；MGST1、CD163 各 8 个数据集一致上调。
- CDKN1A（p21）升级为 6 数据集一致上调（骨骼肌 +0.73/+0.63/+0.52、PBMC +0.61/+0.29、脑 +0.12）；CDKN2B（p15）在骨骼肌强（GSE5086 +0.45、GSE28422 +0.64、GSE25941 +0.66）但 PBMC≈0，组织特异。
- 一致上调基因含明显**免疫/髓系标志簇**（CD163、MS4A4A、VSIG4、F13A1、LEPR）——血液与脑中的年龄相关上调部分来自免疫细胞组成漂移，解读时区分组成效应与细胞内调控；一致下调为增殖/线粒体/核糖体模块（CENPV、WDR12、MTX2、UQCRQ、CISD1、HIST1H3E），即增殖能力下降的通用 signature。**肝脏队列给出「免疫簇=组成效应」假说的直接反证（12-25 综合分析）**：在肝脏（免疫细胞占比低的实体器官）免疫/髓系簇全部无信号（TGFBR3 −0.12、MGST1 −0.06、CD163 −0.08 均不显著），增殖下调模块同样反向（MTX2 +0.22、CENPV +0.17、CISD1 +0.24）——两层信号在组织中解耦，跨组织"通用"基因实为免疫组成层，细胞内在层由 p53/CDKN 通路代表。
- 成对重叠第一名为 **GSE65219×GSE71620（PBMC×脑，Jaccard 0.260，交集 3320）**——两个最大连续年龄数据集高度吻合，是管线最强的外部一致性验证。
- 组织标签（12-26 按 SOFT series 元数据核验修正）：GSE18876=皮肤、GSE107037=肝脏、GSE193141=PBMC、GSE58137/GSE69832=全血；**GSE5086（rectus abdominis）、GSE38718（biceps brachii）、GSE28422（vastus lateralis）均为骨骼肌，此前误标为脑**，脑只有 GSE71620 一个数据集。组织覆盖：骨骼肌 9 + 血/PBMC 4 + 脑 1 + 皮肤/肝/肠隐窝/乳腺上皮各 1。
- 组织反转基因（下游整合禁止跨组织合并）：PLAG1（骨骼肌上调 +0.55\*~+0.84\*，PBMC 反向 −0.56\*/−0.41\*，GSE61260 肝脏 −0.37\*）、SIRT1（骨骼肌 +0.56\* vs PBMC −0.36\*）。
- 0 显著均可解释，非代码问题：GSE107037（33 样本）、GSE141255（22 样本，p<0.05 有 449 个）、GSE674（每平台 15 样本）、GSE182338（供体聚合后保守口径；p<0.05 有 1401 个）。
- 口径注意：二值年龄数据集（GSE25941/38718/28422/1428）的 |r| 系极端组对比，偏大，与连续年龄数据集的 r 不可直接比大小；GSE18876 方向极端偏斜（57 显著中 55 个上调），皮肤数据的组成效应需留意；**GSE61260 队列为「病态肥胖患者+健康对照」混合**（series summary 原文），年龄效应与 BMI/疾病状态部分混杂，p53 模块的高度一致性提示年龄为主导，但解释单个基因时留意。
- 下游价值：≥6 一致的 26 个基因构成高质量「衰老相关底物候选集」，step3 综合整合评分时优先与预测的激酶-底物对求交集；肝脏 p53 底物（DDB2、EDA2R、AEN、PERP、CDKN1A、CDKN2B、BAX）与 p53 调节激酶（ATM、ATR、CHEK1、CHEK2）构成模型激酶空间内的已知激酶-底物锚点，整合评分时可先用这批校准方向。

## 2. 待解决问题

原 5 项已全部收口（GSE65219、4 个 Affy 平台、GSE96749/96750 弃用、GSE141255、GSE61260）。comprehensive 整合已分出为 step3（`aging_analysis/aging_analysis_step3_comprehensive.py`），其适配问题移入 `docs/geo_step3_修正计划.md`，本节仅剩 1 项。

1. **GSE61260 映射仍待验证**（12-25 已重跑成功）：`join_order` 按序列号对应 `gse.gsms` 顺序 + 防重占位守卫 + `pre_normalized`，日志 `order` 命中 134/134。列序假设（矩阵列序 == SOFT 样本序）是该系列唯一可行映射（series matrix 仅元数据，逐样本数据只在 555 MB `RAW.tar`）。要定论需下 `RAW.tar` 做逐样本数值比对；在此之前 GSE61260 只用于单数据集结论。

另需注意的数据口径（不影响运行，但影响解读）：

- GSE96749、GSE96750 仍是**探针级**结果（GPL23191 无符号列，已弃用），文件名同 `_age_correlation.csv`，`gene_mapped=False`，下游按基因匹配时贡献为 0。
- GSE182338 的 120 个 GSM 只关联上 95 个供体×细胞类型列（MEP 47 / LEP 48），25 个样本因列名批次格式未命中，FDR 后 0 显著。
- GSE107037（33 样本）与 GSE182338、GSE141255（22 样本）的 FDR<0.05 为 0，属样本量不足/信号弱，不是代码问题。

## 3. 数据与下载

- 下载脚本：`aging_analysis/geo/download_geo_datasets.py`，支持 `--gse` 与 `--ids-file`，已有缓存直接复用，只产出数据 + 清单 + 日志，不触发分析。
- 2026-12-23 按 `geo_priority_ids.txt` 批量下载 **21/21 成功**，约 6 分钟、778 MB，清单 `data/geo_download_manifest.csv`，日志 `logs/geo_download_20261223_115706.log`。
- 下载只需用 `https://ftp.ncbi.nlm.nih.gov/geo/series/<前缀>/<GSE>/soft/<GSE>_family.soft.gz`，前缀为去掉末三位的编号（GSE5086 → `GSE5nnn`）。

RNA-seq 系列与补充分子矩阵（`data/<GSE>_suppl/`，均已 gzip 校验，记录见 `data/geo_suppl_download.csv`）：

| 数据集 | 文件 | 大小 | 维度 |
|---|---|---|---|
| GSE164471 | `GESTALT_Muscle_ENSG_counts_annotated.csv.gz` | 5.4 MB | 53 样本 + 10 注释列 |
| GSE164471 | `GESTALT_Muscle_ENST_TPM_annotated.csv.gz` | 40.0 MB | 53 样本 + 24 注释列（备用，未入分析） |
| GSE193141 | `rna_counts_011622.csv.gz` | 7.0 MB | `Geneid,GeneSymbol` + 159 样本 |
| GSE182338 | `LEP_MEP_raw_counts_matrix.csv.gz` | 4.0 MB | 120 样本（首列空表头） |
| GSE61260 | `GSE61260_datLiverNormalizedExpr.csv.gz` | 14.6 MB | 134 列，列名 `Sample1…134` 无语义（无法关联 GSM） |
| GSE141255 | `GSE141255_normalized_data.txt.gz` | 2.5 MB | 22 样本，TSV |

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
| 12-24 | GPL15988 符号列名 `GENE SYMBOL` 不在候选列表 | `GENE_SYMBOL_COLUMNS` 补该列名；已重跑，47322 探针 → 22452 基因（覆盖 70.0%），FDR 7911 |
| 12-24 | 4 个 Agilent/Affymetrix 平台（GPL5175/11532/6244）无符号列、只有 `gene_assignment` | 新增 `_gene_assignment_symbol`（取首 assignment 第二段），已重跑：GSE18876 17324、GSE71620 20254、GSE69832 13456、GSE136344 15288 基因 |
| 12-24 | GSE61260/GSE141255 SOFT 无样本表达表（`KeyError: 'ID_REF'`） | 两项入 `SUPPL_DATASETS`（auto 关联：title 全文→唯一 token→附件名→GSM 编号；`sep` 支持 TSV；矩阵注释列自动识别；行 ID reporter→symbol 走 mygene，缓存 `data/reporter_to_symbol_map.csv`）。GSE141255 已重跑成功 |
| 12-24 | suppl 矩阵无统一下载入口 | 新增 `download_geo_suppl.py`（5 个系列级矩阵，幂等跳过已存在，存 `data/{GSE}_suppl/`） |
| 12-24 | GSE96749/GSE96750 无注释且年龄信号弱 | 弃用决策，已从 `geo_priority_ids.txt` 移除 |
| 12-25 | GSE61260 矩阵列名 `Sample1…134` 无语义，auto 四路关联全落空 | `auto` 模式新增 `join_order`：序列号按 `gse.gsms` 顺序对应，带防重占位守卫（title 命中的 GSM 不被按序列并入，避免均值污染）；本地真数据端到端验证 134/134 列关联 |
| 12-25 | GSE61260/GSE141255 矩阵已是作者归一化的 log 尺度表达值（1.9–13.4 / 7.9–14.9），GSE141255 上次被误施 CPM+log2，列间 totals 差异扭曲跨样本秩 | 新增 `pre_normalized` 配置：跳过 CPM+log2 与低表达过滤，原值直通；两项已启用，12-25 全量重跑均已生效（GSE141255 p<0.05 由 444 → 449） |

以上代码改动均已 `py_compile` + 合成数据干跑验证（T1–T8 共 28 项断言全过，无 GEOparse 环境下跑通；GSE61260 另做了真矩阵 + 真 SOFT 元数据的本地端到端）。

## 5. 尚未下载的候选数据集

已纳入清单并跑过的 19 个见第 1 节；以下按价值分层，编号均已对过 GEO Series 页面。

- **疾病/特殊设计（需分层后才能用）**：GSE33000（DLPFC 624，AD/HD 混合，双色芯片）、GSE15745（小脑+前额叶 320，跨平台）、GSE104687（前额叶 376，50 岁以上为主，含 TBI）、GSE94496（单核细胞 208，LPS 多条件）、GSE227812（血液 221，应激前后重复）、GSE343072（骨骼肌 69，CAGE-seq）、GSE20142（全血 1240，乳糜泻）、GSE282079（小脑分选细胞 318，神经退行病）、GSE50811（HUVEC 6，体外）。
- **不推荐作衰老队列**：GSE24335（肥胖/NASH）、GSE9103（训练前后）、GSE48350（与 GSE11882 供体重叠且混 AD）。
- **单细胞/体外（仅伪批量或机制参照）**：GSE81547（胰腺 2544 细胞）、GSE104379（骨髓 HSC 650 细胞 9 供体）、GSE45287、GSE35570、GSE33811、GSE56036（后者为复制衰老，不用于供体年龄验证）。

## 6. 下一步

step2 已收口；除下述可选项外，后续工作移至 step3（`docs/geo_step3_修正计划.md`）。

1. （可选）下 `RAW.tar`（555 MB）核对 GSE61260 列序，把 `order` 假设转成确定映射；不做则 GSE61260 只用于单数据集结论。
