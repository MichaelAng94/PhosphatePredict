# aging_analysis_step3_comprehensive.py 修改计划

> 对象：`aging_analysis/aging_analysis_step3_comprehensive.py`（2026-12-25 由 `aging_analysis/geo/aging_comprehensive_analysis.py` 移入并改名；原 1333 行试点版从未跑通）。
> 目标：把模型预测（376 激酶 × 11,826 位点）与 step2 的 19 个 GEO 衰老数据集基因~年龄相关性结果整合，为每个激酶-底物对打分，输出高信心「衰老相关激酶-底物对」。
> 上游：step2 `aging_analysis/geo/data/{GSE}_age_correlation.csv`（19 个数据集全基因级，结果解读见 `docs/geo_step2_修正计划.md` §1）。
> 状态：2026-12-25 重写完成（1333 行 → 231 行），已合成验证，待 WSL 全量跑。

## 1. 当前状态

- 命令（WSL 项目根目录）：`python aging_analysis/aging_analysis_step3_comprehensive.py`（无参数，路径/权重/阈值全部写死在脚本头常量）。
- 输入（写死）：`prediction/kinase_substrate_predictions.csv`（probability ≥ 0.5）、`origin_data/mapping_epsd_to_gene.csv`、`aging_analysis/geo/data/{GSE}_age_correlation.csv` × 白名单（`geo_priority_ids.txt`，排除 GSE61260——列序假设未定论，step2 §2）。
- 评分口径：按 `数据集|tissue` 组（19 数据集 → 22 组）逐组计算 `r_prod = r_kinase × r_substrate`（两者在该组都 FDR<0.05 才计入，r 缺失（NaN）不计），对级汇总 `n_supported`（计入组数）、`n_conflict`（反向组数）、`consistency`（同向占比）、`mean_r_prod`；总分 `W_MAG × tanh(Σ|r_prod|) + W_SUP × n_supported + W_CON × consistency`（1.0 / 0.5 / 1.0）。
- 高信心：`n_supported ≥ 3 且 consistency ≥ 0.7`。
- 输出（`aging_analysis/step3_results/`）：`kinase_substrate_aging_scores.csv`（全量，含每组 `r_prod::`/`sig::` 明细列）、`high_confidence_aging_pairs.csv`、`anchor_calibration.csv`（ATM/ATR/CHEK1/CHEK2 × DDB2/EDA2R/AEN/PERP/CDKN1A/CDKN2B/BAX 共 28 个 p53 锚点对排位）、`aging_core_pairs.csv`（23 个 ≥6 数据集一致基因的交集对）、`step3_report.md`（计数与指标摘要 + Top 20 表）。
- 日志：控制台 + `step3_results/logs/step3_*.log` 双写，本地保留。

## 2. 重写记录（2026-12-25，已改代码，已验证，待 WSL 跑）

原 1333 行试点版的问题及处理（问题随修复同步删除，下表为重写当日的完整记录）：

| 问题 | 处理 |
|---|---|
| 预测列名 `Probability/Substrate_site` 与实际 `kinase,site,probability` 不符 | 全部按实际列名重写 |
| 映射文件路径指向不存在的仓库根 | 写死 `origin_data/mapping_epsd_to_gene.csv` |
| DEG/共表达/SOFT 解析步（约 500 行）依赖已弃的 3 个试点数据集（GSE113957/11882/8479） | 整体删除：`GEO_DATASETS`、`parse_geo_soft`、`parse_age_*`、`parse_sex_*`、`build_platform_map`、`load_expression_dataset`、`run_deg_analysis`、`annotate_deg_with_predictions`、`run_coregulation_analysis`、`run_correlation_analysis` |
| 可视化步（matplotlib/seaborn，约 250 行）与 argparse 死参数 | 删除；脚本纯数据输出，图表按需另做 |
| `load_geo_age_results` 丢 `tissue` 列、多分组同名基因互相覆盖 | 新 `load_step2_results` 保留全部分组，组键 `数据集|tissue`（如 `GSE58137|whole blood|-|GPL6947`） |
| glob 误扫已弃用的 GSE96749/96750 探针级文件 | 按 `geo_priority_ids.txt` 白名单 + `EXCLUDED_DATASETS` 排除 |
| 旧评分：显著二值化 + 跨数据集直接求和（大样本主导）+ r 符号相乘正负抵消语义混乱 | 新评分见 §1；反向支持单独计 `n_conflict`，不与同向合并 |
| 输出目录 results/result 两个拼写 | 统一 `aging_analysis/step3_results/` |
| `model_kinase_list.txt`（807 个含别名）与预测 kinase 名空间不一致 | 不再使用；直接取预测文件 kinase 列（图节点名） |
| `kinase_mapping_final.csv` 不存在导致 `load_kinase_aliases` 恒空 | 删除该函数 |
| GTEx（step1）接入：`gtex_correlation_results.csv` 不存在，xlsx 为人工汇总 | v1 不接 GTEx，留待后续（见 §4） |
| r 为 NaN 但 significant=True 时污染 r_prod（statsmodels 缺失的降级场景） | 评分加 `pd.notna` 双重防护（合成验证 T-e 覆盖） |
| `to_markdown` 依赖 tabulate（WSL 未必有） | 改 `to_string` |

## 3. 验证（2026-12-25，Mac 合成数据）

- `py_compile` 通过。
- 合成 mini step2 结果（2 数据集 × 4 组，含多 tissue 后缀、NaN+significant 降级形态、白名单外文件）+ mini 预测文件 → 手算期望逐项断言：白名单/EXCLUDED 过滤、对数与去重、`tanh(Σ|r_prod|)+W_SUP×n+W_CON×consistency` 总分逐位对上手算（3.326697 精确一致）、NaN 防护组不计入、无匹配零分、锚点/核心基因标记互斥性（DDB2=锚点底物、TGFBR3=核心一致基因）、高信心筛选、核心交集文件、报告计数与 5 个输出文件齐全，全过。
- 待 WSL 全量跑后回填 §4 运行记录：重点看 p53 锚点对的排位（预期 ATM×DDB2/EDA2R 等 n_supported ≥ 2——脑/骨骼肌/PBMC 都有 CDKN/p53 信号）与高信心对数量。

## 4. 后续（按序）

1. WSL：`python aging_analysis/aging_analysis_step3_comprehensive.py` → 结果分析回填本文档。
2. （可选）GSE61260 RAW.tar 核对列序后解除排除（step2 §2），重跑 step3。
3. （可选）GTEx step1 机器可读输出若补齐，作为组织内共表达证据加入评分。
