# aging_analysis_step1_gtex.py 修正计划与进展

> 目标：`aging_analysis/aging_analysis_step1_gtex.py`（v7，分组织分析）
> 更新：2026-12-22。核心代码修正已完成，合成数据冒烟测试通过；尚未运行完整 GTEx 分析。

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
| 多重检验 | 在每个组织内分别进行 BH-FDR，结果新增 `tissue` 列。 |
| 退出与日志 | 使用 `sys.exit(1)`；记录激酶归一、底物映射和各组织有效结果数量。 |

## 2. 验证结果

- 所有修改后的输入路径均确认存在，Python 导入和语法检查通过。
- 合成预测文件验证了小写列名、别名归一、无效位点跳过、位置和概率保留。
- 合成表达数据验证了两个组织分别输出、正负相关方向、样本数和各组织内 FDR，测试通过。
- 预测中的 376 个激酶名归一为 375 个；唯一合并项为 `PDK1` 与 `PDPK1`，符合别名表规则。
- 未运行完整分析，因此 mygene 在线映射成功率、完整 BED 覆盖率和最终结果分布仍待实测。

## 3. 数据核验基线

- `full_substrate_mapping.csv`：4007 个唯一 EPSD，2593 个有 ENSG，1414 个为空。
- 高置信预测的 3527 个唯一 EPSD 均有记录，其中 2297 个有非空 ENSG。
- `ensp` 列有 2501 行为列表字符串；当前代码已不再依赖它做 ENSG 查询，因此不构成主键阻塞。
- 可与原 ENSP 映射比较的 647 个 EPSD 中，630 个包含原 ENSP，17 个不一致；这些记录仍需数据层面复核，不在代码中静默改写。
- 既有 `gtex_expression_raw.csv` 是旧输出，仅含 81 个基因。完整 BED 目录现已接入，应重新生成后再评估表达覆盖率。

## 4. 当前运行口径与输出

- 默认输入为全量预测，按 `probability` 降序取 Top 100000。
- 默认读取按文件名排序的前 30 个 GTEx 组织，不代表全部组织。
- 主结果仍为 `aging_analysis/gtex/gtex_correlation_results.csv`。
- 输出列包括 `kinase, substrate_epsd, position, probability, tissue, kinase_gencode, substrate_gencode, correlation, p_value, p_value_adj, significant, n_samples`。

## 5. 后续验证

1. 从项目根目录运行完整脚本，留意 mygene 网络映射和完整 BED 读取的资源占用。
2. 检查日志中的激酶映射成功率、底物非空 ENSG 覆盖率、目标基因数及各组织有效结果数。
3. 从非项目根目录再做一次路径冒烟运行，确认路径修复在实际入口生效。
4. 复核 1414 个空 ENSG 和 17 个 ENSP 不一致记录，保留处理留痕。
5. 如需缩小运行规模，可改用 `kinase_substrate_high_conf.csv`；如需全组织结论，应调整 `max_tissues=30`。
