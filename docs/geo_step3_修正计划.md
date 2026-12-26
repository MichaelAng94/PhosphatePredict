# aging_analysis_step3_comprehensive.py 修改计划

> 对象：`aging_analysis/aging_analysis_step3_comprehensive.py`（2026-12-25 由 `aging_analysis/geo/aging_comprehensive_analysis.py` 移入并改名；原 1333 行试点版从未跑通）。
> 目标：把模型预测（376 激酶 × 11,826 位点）与 step2 的 19 个 GEO 衰老数据集基因~年龄相关性结果整合，为每个激酶-底物对打分，输出高信心「衰老相关激酶-底物对」。
> 上游：step2 `aging_analysis/geo/data/{GSE}_age_correlation.csv`（19 个数据集全基因级，结果解读见 `docs/geo_step2_修正计划.md` §1）。
> 状态：2026-12-25 重写及二轮修正完成；2026-12-26 组织映射修正（3 个数据集 brain→muscle，见 §5.4/§6.5），待 WSL 三轮重跑出最终高信心名单。

## 1. 当前状态

- **2026-12-25 19:07 二轮全量运行完成**：预测 52310 对（prob≥0.5）→ EPSD 映射 2532 条 → 可评分 39028 对；supported≥1 组 17191；非自磷酸化高信心 728；p53 底物对 77（supported 63）；核心交集 83。日志 `step3_results/logs/step3_20261225_190700.log`。
- 当前 728 条不是最终定稿：发现 GSE28422 组织映射错误；仅修正该映射的离线敏感性重算为 716 条，重点候选不变，详见 §6.5。
- 命令（WSL 项目根目录）：`python aging_analysis/aging_analysis_step3_comprehensive.py`（无参数，路径/权重/阈值全部写死在脚本头常量）。
- 输入（写死）：`prediction/kinase_substrate_predictions.csv`（probability ≥ 0.5）、`origin_data/mapping_epsd_to_gene.csv`、`aging_analysis/geo/data/{GSE}_age_correlation.csv` × 白名单（`geo_priority_ids.txt`，排除 GSE61260——列序假设未定论，step2 §2）。
- 评分口径：按 `数据集|tissue` 组（清单 19 个数据集，排除 GSE61260 后 18 个 → 21 组）逐组计算 `r_prod = r_kinase × r_substrate`（两者在该组都 FDR<0.05 才计入，r 缺失（NaN）不计），对级汇总 `n_supported`（计入组数）、`n_conflict`（反向组数）、`consistency`（同向占比）、`mean_r_prod`；总分 `W_MAG × tanh(Σ|r_prod|) + W_SUP × n_supported + W_CON × consistency`（1.0 / 0.5 / 1.0）。
- 高信心：非自磷酸化，且 `n_supported_tissue ≥ 2`、`consistency_tissue ≥ 0.7`；自磷酸化单独输出。
- 输出（`aging_analysis/step3_results/`）：`kinase_substrate_aging_scores.csv`（全量，含每组 `r_prod::`/`sig::` 明细列）、`high_confidence_aging_pairs.csv`、`all_autophos_pairs.csv`、`anchor_calibration.csv`（底物属于 p53 靶集的宽口径结果）、`aging_core_pairs.csv`（23 个 ≥6 数据集一致基因的交集对）、`step3_report.md`（计数与指标摘要 + Top 20 表）。
- 日志：控制台 + `step3_results/logs/step3_*.log` 双写，本地保留。

## 2. 重写记录（2026-12-25，已完成首轮全量运行）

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
- 待 WSL 全量跑后回填运行记录：重点看 p53 锚点对的排位（预期 ATM×DDB2/EDA2R 等 n_supported ≥ 2——脑/骨骼肌/PBMC 都有 CDKN/p53 信号）与高信心对数量。**实际结果与预期不符：锚点为 0**，原因见 §4 第 2 条。

## 4. 运行记录（2026-12-25 15:03，WSL 全量）

首次运行直接报错：`FileNotFoundError: .../step3_results/logs/step3_*.log`——`main()` 只建了 `RESULT_DIR`，未建 `LOG_DIR`。修 1 行（`LOG_DIR.mkdir(parents=True, exist_ok=True)`）后跑通。

另加 3 行非评分改动：`is_self = kinase == substrate_gene` 标记列 + 报告计数，用于识别自磷酸化对（不改权重与筛选）。

| 指标 | 数值 |
|---|---|
| 预测对（prob≥0.5） | 52310 |
| 可评分对（EPSD 映射后去重） | 39028 |
| supported（≥1 组双显著） | 17191（44.0%） |
| 高信心（≥3 组且一致≥0.7） | 273 |
| ├ 其中自磷酸化 | 212 |
| └ 非自磷酸化 | 61（涉及 18 个激酶） |
| 衰老核心基因交集对 | 83 |
| p53 锚点对 | **0** |

三个必须知道的结论：

1. **自磷酸化对系统性霸榜**：全量 884 个 `kinase==substrate` 对中 746 个 supported≥1；`r_prod = r²` 恒为正，`consistency` 恒 1.0，自动顶到榜首（原 Top 20 全是 LRRK2 自磷酸化）。高信心 273 对里 212 个是自磷酸化，**62% 的名额被结构偏倚占用**。解读时应排除 `is_self`，或后续把自磷酸化单独成表。
2. **p53 锚点全部落选，不是代码问题**：ATM/ATR/CHEK1/CHEK2 × 7 个底物的 40 个候选对里，概率最高只有 **0.3226**（CHEK1–CDKN1A S146），全部低于 `MIN_PROB=0.5`，被入口过滤。即模型对经典 p53 通路打分偏低，锚点校准在当前阈值下不可用；要么降阈值单独看这 40 对，要么换锚点集。
3. **排除自磷酸化后的真实 Top**（高信心 61 对）：
   - RPS6KA5–CDKN1A S146（5 组支持、一致 0.80、prob 0.68）——与 step2「CDKN1A 在 6 数据集一致上调」吻合，是最可信的一对。
   - LATS2–CDKN1A S146（4 组全一致、prob 0.63）。
   - PDK2–PDHA1 S232/S293/S300（3 组全一致、prob≈0.998）——丙酮酸脱氢酶抑制性位点，代谢衰老方向合理。
   - MARK1–MAPT S673（3 组全一致），CAMK2G–PLEC S4642（4 组、一致 0.75）。
   - 核心基因交集 83 对里，CDKN1A 位点被 RPS6KA5/LATS2/PRKCZ/PKN1 多方命中，是当前信号最集中的节点。

## 5. 二轮修正（2026-12-25，已完成全量重跑）

§5 方案已实施（脚本 231 → 272 行）：

1. **自磷酸化对隔离**：`is_self` 全量标记保留；高信心文件、Top 榜、核心交集文件均排除 `is_self`；自磷酸化对单独输出 `all_autophos_pairs.csv`；报告计数区分。
2. **组织去重计数**：新增 `TISSUE_OF_DATASET` 映射（18 数据集 → brain/muscle/blood/skin/liver/intestine/breast 七类）与 `n_supported_tissue`（组织内取 |r_prod| 最大组代表）、`consistency_tissue` 列；高信心门槛改为 `n_supported_tissue ≥ 2 且 consistency_tissue ≥ 0.7`（HIGH_CONF_MIN_TISSUES=2，跨组织 2 个独立来源）。总分公式不变（仍按组）。
3. **锚点校准改宽口径**：`anchor_calibration.csv` 改为「底物基因 ∈ p53 靶集（DDB2/EDA2R/AEN/PERP/CDKN1A/CDKN2B/BAX）」的对，不再要求 p53 激酶×p53 底物双端；报告附 p53 底物对 Top 5。概率门槛仍为 MIN_PROB=0.5（宽口径下 CDKN1A 的 56+ 对已能入内，覆盖原 40 对 0 命中问题）。
4. **组织映射修正（2026-12-26）**：按 SOFT series 元数据核验，`TISSUE_OF_DATASET` 中 GSE5086（rectus abdominis）、GSE38718（biceps brachii）、GSE28422（vastus lateralis）三个数据集均由 brain 修正为 muscle（§6.5 原只发现 GSE28422，核验后为三处同源错误）；脑只剩 GSE71620 一个数据集。修正后组织分布：muscle 9 + blood 4 + brain 1 + skin/liver/intestine/breast 各 1。验证：py_compile + 合成回归 3 项断言全过（组织去重、自磷酸化组织级、输出三件套），映射常量断言通过。

验证：`py_compile` 通过；合成场景（2 数据集同组织 + 1 数据集异组织）8 项断言全过——`n_supported=3` vs `n_supported_tissue=2` 去重、组织代表取 |r_prod| 最大、`consistency_tissue=0.5` 被高信心正确排除、总分公式逐位一致（2.644367）、自磷酸化隔离文件、宽口径锚点（DDB2 底物对入榜）、报告口径。

## 6. 二轮全量结果分析（2026-12-25 19:07）

日志：`aging_analysis/step3_results/logs/step3_20261225_190700.log`。输入与首轮相同，可评分对和 supported 数量完全不变；变化来自二轮筛选口径，不是输入数据变化。

### 6.1 总览

| 指标 | 首轮 | 二轮 |
|---|---:|---:|
| 预测对（prob≥0.5） | 52310 | 52310 |
| 可评分对 | 39028 | 39028 |
| supported≥1 组 | 17191 | 17191 |
| 高信心 | 273（含自磷酸化 212） | **728（全部非自磷酸化）** |
| 自磷酸化 | 混在高信心与 Top 榜 | 884 条单独输出；335 条达到组织门槛但未混入高信心 |
| p53 锚点 | 双端窄口径 0 | 宽口径 77，supported 63，高信心 1 |
| 核心基因交集 | 83 | 83，其中高信心 8 |

自磷酸化隔离已生效：高信心文件与 884 条自磷酸化结果交集为 0。原 LRRK2 自磷酸化霸榜问题已消失。

### 6.2 为什么高信心从 61 增至 728

在同一份二轮全量表上按旧非自磷酸化口径（≥3 组且组一致性≥0.7）重算仍为 61 对；新口径为 728 对。两者交集 59，新增 669，旧有但被新口径排除 2，净增 667。

- 新门槛从“至少 3 组”改为“至少 2 个组织”，门槛实际放宽。667 条新增仅有 2 组支持；另 2 条因组织聚合后一致性升至 1 而进入。
- 728 条中，718 条只有 2 个组织支持，667 条只有 2 组支持；726 条零组冲突，组织一致性全部为 1。
- 被排除的 2 条旧高候选为 RPS6KA5–CDKN1A S146（组织一致性 2/3）和 CAMK2G–PLEC S4642（组织一致性 0.5）。前者虽总分 4.1715、高于所有新高候选，但有方向冲突，不应列为首选。
- 728 是位点级三元组数，只对应 **369 个唯一激酶–底物关系**、635 个位点、90 个激酶和 249 个底物。151 个多位点关系贡献 510 行（70.0%），不能把 728 解释为 728 个独立调控关系。
- 位点展开最明显的例子是 MAP3K2–LRRK2：一个关系贡献 48 行。支持来源也高度集中，455/728 行（62.5%）的全部支持只来自 GSE65219（PBMC）与 GSE71620（brain）。

### 6.3 当前优先候选

第一优先级为“至少 4 组、至少 3 组织、零冲突、组织一致性 1”，只有 4 条位点记录、2 个关系：

| 关系 | 位点 | probability | 组/组织支持 | mean_r_prod | total_score |
|---|---|---:|---:|---:|---:|
| LATS2–CDKN1A | S146 | 0.6304 | 4/3 | 0.2125 | 3.6910 |
| RPS6KA5–HMGN1 | S7/S21/S25 | 0.9345–0.9548 | 4/3 | 0.1853 | 3.6298 |

RPS6KA5–HMGN1 的三个位点共享同一套 GEO 证据，应视为一个关系的三个位点，不是三份独立证据。

第二优先级为 3 组、2 组织、零冲突的代表关系：

- **PDK2–PDHA1 S232/S293/S300**：probability≈0.9984，mean_r_prod=0.3095，total_score=3.2298。
- **MARK1–MAPT**：7 个位点共享同一证据，mean_r_prod=0.2053，total_score=3.0483；可优先复核 probability 较高的 S641/S622/S610 等。

后续排序应先排除方向冲突，再比较组织和组支持数，不宜只按 total_score 排名。

### 6.4 p53 锚点与核心基因

- 77 个宽口径 p53 底物对仅覆盖 CDKN1A（68）和 BAX（9）；63 个 supported≥1，但只有 **LATS2–CDKN1A S146** 进入新高。
- ATM/ATR/CHEK1/CHEK2 仍未进入锚点表或新高表，经典 p53 激酶锚点校准依然偏弱；这不等于它们在全量表中没有记录。
- 83 个核心基因对由 CDKN1A 56、LPP 15、CD163 7、TGFBR3 5 构成；与新高交集 8 条，实际归为 LATS2–CDKN1A、TGFBR1–TGFBR3、YES1–LPP、FGR–LPP 4 个关系。

### 6.5 GSE28422 组织映射问题与敏感性重算

step2 结果将 GSE28422 标为 `Vastus lateralis muscle`，但脚本 `TISSUE_OF_DATASET` 将其写成 `brain`。因此部分肌肉证据被误计为跨组织证据。

- 当前 728 条中，85 条包含 GSE28422 支持；其中 **50 条只有 GSE25941 与 GSE28422 两个肌肉数据集支持**，按正确组织归属只有 1 个组织，不应满足跨组织门槛。
- 仅将 GSE28422 改为 muscle 的离线敏感性重算得到 **716 条**：原结果保留 676、移除 52，另有 40 条因组织代表值和一致性变化而进入。
- 上述第一、第二优先级关系全部保留；RPS6KA5–CDKN1A 仍因组织一致性 2/3 被排除；p53 高信心 1 条和核心基因交集 8 条均不变。
- 716 是敏感性估计，不是已生成结果。当前 728 可作为探索性清单，但修正映射并重跑前不应作为最终高信心名单。
- **12-26 补充核验**：对全部 18 个数据集逐一核对 SOFT series 元数据，发现误标不止 GSE28422——**GSE5086 与 GSE38718 同为骨骼肌（rectus abdominis / biceps brachii），此前也误标为脑**；已随 §5.4 一并修正。三处同时修正后，上述 716（仅修 GSE28422 的估计）不再适用——GSE5086（239 FDR）与 GSE38718（1272 FDR）从脑并入肌肉池，会同时造成双向变化（原「脑+肌肉」组合从 2 组织降为 1 组织的排除，与原「脑+脑」组合升为 2 组织的进入），最终数字以 WSL 三轮重跑为准。

### 6.6 当前结论

技术上，step3 已稳定跑通，自磷酸化偏倚已隔离，能够得到可复核的跨数据集候选。生物学上，当前最稳健的是 **LATS2–CDKN1A** 与 **RPS6KA5–HMGN1**，其次是 **PDK2–PDHA1**、**MARK1–MAPT**。这些仍是“预测 + GEO 表达相关证据”，不是实验验证或因果证明。

## 7. 后续（按序）

1. 【已改代码，12-26】组织映射修正完成——范围由 §7 原定的 GSE28422 一处扩为三处（§5.4）。WSL 重跑 `python aging_analysis/aging_analysis_step3_comprehensive.py`，以三轮输出替换当前探索性名单（728/716 均不再适用）。
2. 对 §6.3 的优先关系做关系级汇总和文献复核，避免多位点重复占用候选名额（在三轮输出上进行）。
3. （可选）GSE61260 RAW.tar 核对列序（step2 §2），验证通过解除排除后重跑。
4. （可选）GTEx step1 机器可读输出若补齐，作为组织内共表达证据加入评分。
