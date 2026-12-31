# dbPTM 补标签 + 一致性比较 + 数据字典定稿：执行计划

- 日期：2026-12-31（二稿：采纳评审意见——GEO 覆盖率口径统一、S4 拆训练已见/未见、S1 增加残基校验）
- 对应总计划：`docs/投稿时间计划_NMI.md` P0–P1 网络图谱收尾三项；硬性节点 **2027-01-24 前完成**（上游节点：预印本 2027-03-08、投 NMI 2027-03-29）
- 上游状态：`docs/site_expansion_network_plan.md`（第十次修订）语境证据三处已接入，边覆盖（「有实际证据内容」口径）GTEx 59.5% / GEO 57.6% / SenNet 69.0%，激酶名归一完成；本计划是扩展层最后一组收尾项。注意：`extension_summary.json` 的 `geo_edge_coverage=0.6787` 是「有评分覆盖」口径（含 57% 无证据的零分行，即 `n_supported=0`），与文档口径不一致，S5 定稿时统一按 supported≥1 重算或在字典中改注口径。
- 环境分工：数据下载与解析在 **WSL /mnt/d/PhosphatePredict**；轻量 join / 统计 / 报告可在本机 Mac 仓库完成（本地产物齐全）。

## 0. 只读盘点结论（2026-12-31，本机实测）

| 项 | 数值 | 来源 |
|---|---|---|
| 扩展层观测位点 | 47,926（A 11,354 / B 36,572） | `extension_summary.json` |
| **无激酶标签位点（补标签对象）** | **34,820，全部为 B 层**：S 28,869 / T 4,767 / Y 1,184 | `extension_sites.csv.gz` 逐行统计 |
| UniProt 键格式 | acc6 标准形式 47,586；isoform（`Pxxxxx-2`）304；RefSeq `NP_/XP_` 18；其他零散 18 | 同上 |
| dbPTM 2025 磷酸化实验位点 | 1,615,054（tab 分隔：UniProt ID、位置、PTM 类型、±10aa 窗口） | dbPTM download 页（2025 版，NAR 2025 更新） |
| dbPTM 上游激酶调控关系 | 56,922 条（源自 UbiNet 2.0 / GPS 5.0 / PSP / UniProtKB） | 同上 |
| 模型预测文件 | 本地 `prediction/kinase_substrate_predictions.csv`（444.7 万行，表头小写 `kinase,site,probability`）可用 | 本机实测 |

对接键：`extension_sites` 的 `uniprot + position + residue` ↔ dbPTM 磷酸化位点的 `UniProt ID + position`。isoform 需截断 `-` 后缀回基 accession；RefSeq ID 的 18 个位点按无 dbPTM 对接处理并如实记录。

## 1. 核心原则（与既有计划一致）

- 不动模型、图、checkpoint、训练切分与预测文件；全部新增为独立输出文件，不覆盖 `extension_edges.csv.gz` 等旧产物。
- dbPTM 只作「带来源的注释证据」：其位点/激酶标签进入扩展层的标签字段，**不进入训练真值，不与模型概率合成总分**。
- 激酶名统一走已建成的 `KinaseNamer`（KinBase 语义）+ `origin_data/kinase_alias_map.csv`（1,264 行）归一，dbPTM 的 `CHK2_HUMAN` 式写法需先剥 `_HUMAN` 后缀。
- 增量先度量、后接入：若 dbPTM 对无标签位点的实际增量低于 Gate 阈值，如实记录「已评估、增量有限」，不硬凑数。

## 2. 步骤拆解（交付物 / 依赖 / 优先级）

| 步骤 | 内容 | 交付物 | 依赖 | 优先级 | 建议窗口 |
|---|---|---|---|---|---|
| S0 计划定稿 | 本文档；用户确认口径 | `docs/dbptm_annotation_plan.md`（本文档） | 无 | P0 | 今天（12-31） |
| S1 下载与解析 | WSL 下载 dbPTM 磷酸化位点表与激酶–底物关系导出；`data_prep/parse_dbptm.py` 解析为 `(uniprot, position, residue, kinase)` 规范表，激酶名剥 `_HUMAN` 后过 KinaseNamer；join 时用 dbPTM ±10aa 窗口与 PTM 类型核对序列残基（isoform 截断 `-` 后缀后的位置偏移重点核查），不匹配的记入解析报告 json | `origin_data/dbptm/`（解析表 + 解析报告 json） | S0 | P0 | 01-04–01-06 |
| S2 增量度量（Gate） | 只读 join：dbPTM 标签 × 34,820 无标签 B 层位点；输出「能补上标签的位点数、重复率、按残基分布」 | `analysis/dbptm_increment_report.md` + json | S1 | P0 | 01-06–01-08 |
| S3 接入扩展层 | `network/integrate_dbptm.py`：新增 dbPTM 标签边输出为独立文件 `extension_edges_dbptm.csv.gz`；`n_kinase_labels` 等字段更新只写新版汇总 json | 新版扩展层增量文件 + 汇总 json + 本文档 §6 结果段 | S2 Gate 通过 | P1 | 01-08–01-12 |
| S4 一致性比较 | 库内 16,323 条已知关系边 vs 模型预测，**拆两组分别呈现**：与核心网络重合约 11,944 条（标签来源与训练同源，作**复现率**）与不重合约 4,400 条（训练未见，作**泛化指标**）；报告口径统称「注释一致性」，不作独立验证表述。指标：注释激酶在 376 候选中的 rank / Top-5 / AP，按残基与激酶家族分层；对照随机基线 | `network/results/annotation_consistency_report.md` + 明细 csv | S0（可用现有文件，与 S1–S3 并行） | P0 | 01-04–01-10 |
| S5 数据字典定稿 | 核对 STY、来源、语境筛选口径；把 dbPTM 字段与覆盖率口径（GEO 按 supported≥1）写入字典；统一 `extension_summary.json` 覆盖率字段口径；补版本记录（版本号、生成时间、输入文件清单与大小） | `network/results/data_dictionary.md` 定稿 + `version_record.json` | S3、S4 | P1 | 01-12–01-20 |
| S6 收口 | 更新 `site_expansion_network_plan.md`（第十次修订）与 `投稿时间计划_NMI.md` 勾稽状态；git 提交 | 计划文档更新 + 提交 | S2–S5 | P1 | ≤01-24 |

关键路径：S0 → S1 → S2 → S3 → S5 → S6；S4 独立可先行（本地预测文件已就绪），不阻塞 S1。

## 3. Gate 设计

- **S2 增量 Gate**：dbPTM 为无标签 B 层位点新增 ≥2,000 个带标签位点 → 执行 S3；新增 <2,000 → 记录增量数字与重复来源分解（PSP/UniProt 已覆盖部分），并入字典「已评估来源」段，S3 降级为可选。
- **S4 报告口径 Gate**：一致性结论无论方向均如实写入报告（沿用 Y 位点差距如实记录的先例），不做选择性呈现。

## 4. 已识别风险与退路

| 风险 | 影响 | 退路 |
|---|---|---|
| dbPTM 逐位点「激酶–位点」关系无批量导出（download 页主表只有位点，激酶关系在网页/调控网络模块） | S1 拿不到直接可 join 的标签表 | ① 按 dbPTM 网页逐激酶导出（376 库内激酶可脚本化但需网页抓取授权）；② 仅取位点表做「dbPTM 观测确认」字段（无激酶归因），激酶标签增量改由 S2 如实记为受限；③ 评估 iPTMnet / Signor 等替代源（需另立小计划，不擅自扩源） |
| dbPTM 标签与 PSP/UniProt 高度同源（上游关系即源自 PSP/UniProtKB） | 实际增量可能很小 | 正是 S2 Gate 存在的原因：先度量再接入，避免为引入而引入 |
| 已知关系边与模型训练标签同源（PSP/UniProt 是训练标签来源） | S4 一致性比较若整体呈现，会被误读为独立验证 | S4 拆「训练已见（复现率）」与「未见（泛化指标）」两组分别呈现，报告不用「独立验证」措辞 |
| isoform / RefSeq 键错位 | 少量位点 join 失败 | isoform 截断后缀；RefSeq 18 个按无对接记录；数字进解析报告 |
| 185MB 预测文件反复扫描 | S4 耗时 | 一次性提取「无标签 B 层位点 × 376 激酶」子矩阵缓存为中间文件（不入 git） |

## 5. 明确不做

- 不重训、不重建图、不接入离图模型边（S/T 路由评估是另一独立项，不在本计划内）。
- 不把 dbPTM/GPS 预测性关系当作实验观测真值；GPS 5.0 来源的关系标注为预测证据并单独标记。
- 不做在线数据库、不做跨物种映射。

## 6. 执行结果（待填）

S1–S5 完成后在此追加实际数字：dbPTM 解析规模、无标签位点增量、一致性指标、字典版本号与日期。
