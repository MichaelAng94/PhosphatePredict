# aging_analysis_step1_gtex.py 修正计划与进展

> 目标：`aging_analysis/aging_analysis_step1_gtex.py`（v7，分组织分析）
> 更新：2026-12-22。核心代码修正和合成数据冒烟测试已完成；完整 GTEx 分析于 14:41 启动、15:12 成功结束。

## 1. 已完成的代码修正

| 项目 | 当前状态 |
|---|---|
| 项目路径 | 已加入 `PROJECT_ROOT`，输入输出不再依赖当前工作目录。 |
| GTEx 表达矩阵 | 已接入 `origin_data/expression_matrices/GTEx_Analysis_v11_eQTL_expression_matrices`，目录存在。 |
| GTEx 组织清单 | 已接入 `aging_analysis/gtex/data/gtex_tissue_list.json`。 |
| 预测输入 | 已统一为 `prediction/kinase_substrate_predictions.csv`，修复复数目录错误。 |
| 激酶名标准化 | 已删除手写字典，统一使用 `data_prep/kinase_names.py` 的 `KinaseNamer` 和项目别名表。 |
| 激酶分析范围 | 改为从预测文件的 `kinase` 唯一值生成，不再依赖外部激酶清单决定本次范围。 |
| 预测解析 | 使用真实列 `kinase/site/probability`；位点按 `^(EP\d+)_([STY])(\d+)$` 完整校验，保留位置和预测概率。 |
| 底物映射 | 改为 `epsd_id → ensg` 直连；ENSP 仅保留作溯源，不再把 ENSP 列表字符串作为查询键。 |
| 输入校验 | 检查必需列、重复 EPSD 和表达目录；失败时给出明确错误。 |
| 相关性计算 | 改为按组织分别计算 Pearson；至少 10 个完整样本，跳过恒定表达和非有限结果。 |
| 同基因配对 | 激酶与底物落到同一 ENSG 时单独计数并跳过，避免重复列选择触发 `Series is ambiguous`。 |
| 多重检验 | 在每个组织内分别进行 BH-FDR，结果新增 `tissue` 列。 |
| 退出与日志 | 使用 `sys.exit(1)`；记录激酶归一、底物映射和各组织有效结果数量。 |
| 本地日志 | 每次完整运行在 `aging_analysis/gtex/logs` 新建带时间戳的 UTF-8 日志，同时保留控制台输出。 |

## 2. 验证结果

- 所有修改后的输入路径均确认存在，Python 导入和语法检查通过。
- 合成预测文件验证了小写列名、别名归一、无效位点跳过、位置和概率保留。
- 合成表达数据验证了两个组织分别输出、正负相关方向、样本数和各组织内 FDR，测试通过。
- 预测中的 376 个激酶名归一为 375 个；唯一合并项为 `PDK1` 与 `PDPK1`，符合别名表规则。
- 同基因配对合成测试通过：1 条同基因记录被跳过，其余两个组织的正负相关和 FDR 结果正常。
- 完整运行中 mygene 映射成功 374/375，唯一未命中为 `STLK3`；Top 100000 预测全部通过位点解析。
- 30 个组织共匹配 2572/2684 个目标基因，重新生成表达原始数据 27704235 行，表达矩阵为 11186 × 2572。
- 相关性前过滤：激酶无映射 374、底物无映射 23729、同基因 955，进入表达匹配 74942 对。
- 30 个组织全部计算完成，输出 2021054 条激酶—底物—组织结果；各组织内 BH-FDR<0.05 的结果为 1384016 条。

## 3. 数据核验基线

- `full_substrate_mapping.csv`：4007 个唯一 EPSD，2593 个有 ENSG，1414 个为空。
- 高置信预测的 3527 个唯一 EPSD 均有记录，其中 2297 个有非空 ENSG。
- `ensp` 列有 2501 行为列表字符串；当前代码已不再依赖它做 ENSG 查询，因此不构成主键阻塞。
- 可与原 ENSP 映射比较的 647 个 EPSD 中，630 个包含原 ENSP，17 个不一致；这些记录仍需数据层面复核，不在代码中静默改写。
- 14:41 前的 `gtex_expression_raw.csv` 为仅含 81 个基因的旧输出；本次完整 BED 运行已重新生成，覆盖 2572 个目标基因。

## 4. 当前运行口径与输出

- 默认输入为全量预测，按 `probability` 降序取 Top 100000。
- 默认读取按文件名排序的前 30 个 GTEx 组织，不代表全部组织。
- 主结果仍为 `aging_analysis/gtex/gtex_correlation_results.csv`。
- 输出列包括 `kinase, substrate_epsd, position, probability, tissue, kinase_gencode, substrate_gencode, correlation, p_value, p_value_adj, significant, n_samples`。
- 本次日志：`aging_analysis/gtex/logs/aging_step1_gtex_20261222_144128.log`。

**本次生成文件（均已确认存在）：**

| 文件 | 规模 | Git 处理 |
|---|---:|---|
| `aging_analysis/gtex/data/gtex_expression_raw.csv` | 27704235 行，2273741029 B（约 2.27 GB） | 已加入 `.gitignore`；已取消 Git 跟踪，本地文件保留。 |
| `aging_analysis/gtex/data/gtex_expression_matrix.csv` | 11186 × 2572，544801129 B（约 545 MB） | 已加入 `.gitignore`，当前未跟踪。 |
| `aging_analysis/gtex/gtex_correlation_results.csv` | 2021054 行 × 12 列，343786405 B（约 344 MB） | 已加入 `.gitignore`，当前未跟踪。 |

注意：`.gitignore` 不能自动排除已跟踪文件。本次对 raw CSV 使用了 `git rm --cached`，因此暂存区会显示删除；其含义是下一次提交后仓库不再跟踪该文件，不会删除本地文件，也不会清除既有历史。

## 5. 后续验证

1. 完整运行、表达覆盖统计和结果落盘已完成；后续可抽查显著结果及组织间一致性。
2. 复核 1414 个空 ENSG 和 17 个 ENSP 不一致记录，保留处理留痕。
3. 三个大文件已忽略；raw CSV 的取消跟踪和 `.gitignore` 修改已暂存，提交前确认暂存区中的 raw 删除符合预期。
4. 如需缩小运行规模，可改用 `kinase_substrate_high_conf.csv`；如需全组织结论，应调整 `max_tissues=30`。

## 6. 扩展层语境覆盖补充运行（2026-12-31 已完成）

- **背景**：信号网络扩展层（`docs/site_expansion_network_plan.md` §3.5）含观测已知关系边 18,737 条，约 6,800 条不在模型预测对内；旧 GTEx 相关表按预测对生成，这些边没有对应行，扩展层 GTEx 边覆盖率仅 49.3%。
- **做法**：`aging_analysis/gtex/gtex_extension_correlations.py` 读 `network/results/extension_edges.csv.gz`，跳过 `FAMILY_*` 与旧结果已覆盖的 9,236 对后，用 `data/` 下已缓存的两个表达矩阵（30 + 20 组织）和 `kinase_gencode_mapping.csv` / `substrate_gencode_mapping.csv` 在内存中按原口径计算（≥10 完整样本、组织内 BH-FDR、同基因配对跳过），不重读 BED、不落 raw/matrix 中间文件。
- **结果**：待补充 7,258 对 → 激酶与底物映射齐全 2,513 对 → `gtex_correlation_results_ext.csv` 93,641 行 / 1,916 对 / 50 组织；显著 65,157（69.6%），平均 r 0.076，中位样本 298，与旧结果（68.5% / 68.9%）同量级。
- **覆盖提升**：非家族扩展对 56.0%（9,236/16,494）→ 67.6%（11,152/16,494）；按 18,737 条全边口径 49.3% → 59.5%。
- **未覆盖原因**：3,723 对的底物 EPSD 在 `substrate_gencode_mapping.csv` 中无 ENSG（多为 KinoPlex/AFK 新增位点），另有 105 个基因不在缓存矩阵内；补齐需重建底物 ENSG 映射或重提取 BED，本次未做，映射口径不变。
- **接入（已完成）**：`network/build_extension_layer.py` 的 `gtex_evidence()` 先把补充结果与主/扩展结果合并、再按位点聚合（组织数、显著组织数、中位 r、最大 |r| 均按 50 组织重算），`extension_summary.json` 的 `gtex_edge_coverage` 已由 0.4929 更新为 **0.5952**（非核心边 0.441、核心重合边 0.683）。
