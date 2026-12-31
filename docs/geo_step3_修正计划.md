# aging_analysis_step3_comprehensive.py 修改计划

> 对象：`aging_analysis/aging_analysis_step3_comprehensive.py`（2026-12-25 由 `aging_analysis/geo/aging_comprehensive_analysis.py` 移入并改名；原 1333 行试点版从未跑通）。
> 目标：把模型预测（376 激酶 × 11,826 位点）与 step2 的 19 个 GEO 衰老数据集基因~年龄相关性结果整合，为每个激酶-底物对打分，输出高信心「衰老相关激酶-底物对」。
> 上游：step2 `aging_analysis/geo/data/{GSE}_age_correlation.csv`（19 个数据集全基因级，结果解读见 `docs/geo_step2_修正计划.md` §1）。
> 状态：2026-12-28 第四轮全量运行完成；§7.1 GTEx 校验层、§7.2 关系级文献复核与 §7.3 分层/冲突输出均已通过 WSL 真实数据验证，结果见 §6.8；§7.4 维持暂缓。

## 1. 当前状态

- **2026-12-28 15:29 第四轮全量运行完成**：既有评分结果不变（高信心 727）；新增严格名单 60、长尾候选池 667、组织方向冲突 1971；GTEx 有值高信心对 680（93.5%）。日志 `step3_results/logs/step3_20261228_152929.log`。
- **2026-12-26 20:00 三轮全量运行完成**：预测 52310 对（prob≥0.5）→ EPSD 映射 2532 条 → 可评分 39028 对；supported≥1 组 17191；非自磷酸化高信心 **727**；自磷酸化组织级达标 390；p53 底物对 77（supported 63）；核心交集 83。日志 `step3_results/logs/step3_20261226_200043.log`。
- 当前输出已包含 GSE5086、GSE38718、GSE28422 三处 brain→muscle 修正，替代二轮 728 条及仅修 GSE28422 的 716 条敏感性估计。
- 命令（WSL 项目根目录）：`python aging_analysis/aging_analysis_step3_comprehensive.py`（无参数，路径/权重/阈值全部写死在脚本头常量）。
- 输入（写死）：`prediction/kinase_substrate_predictions.csv`（probability ≥ 0.5）、`origin_data/mapping_epsd_to_gene.csv`、`aging_analysis/geo/data/{GSE}_age_correlation.csv` × 白名单（`geo_priority_ids.txt`，排除 GSE61260——列序假设未定论，step2 §2）。
- 评分口径：按 `数据集|tissue` 组（清单 19 个数据集，排除 GSE61260 后 18 个 → 21 组）逐组计算 `r_prod = r_kinase × r_substrate`（两者在该组都 FDR<0.05 才计入，r 缺失（NaN）不计），对级汇总 `n_supported`（计入组数）、`n_conflict`（反向组数）、`consistency`（同向占比）、`mean_r_prod`；总分 `W_MAG × tanh(Σ|r_prod|) + W_SUP × n_supported + W_CON × consistency`（1.0 / 0.5 / 1.0）。
- 高信心：非自磷酸化，且 `n_supported_tissue ≥ 2`、`consistency_tissue ≥ 0.7`；自磷酸化单独输出。
- 输出（`aging_analysis/step3_results/`）：`kinase_substrate_aging_scores.csv`（全量，含每组 `r_prod::`/`sig::` 明细列）、`high_confidence_aging_pairs.csv`（727 条）、`high_confidence_strict.csv`（60 条）、`high_confidence_candidate_pool.csv`（667 条）、`all_autophos_pairs.csv`、`anchor_calibration.csv`（底物属于 p53 靶集的宽口径结果）、`aging_core_pairs.csv`（23 个 ≥6 数据集一致基因的交集对）、`conflict_pairs.csv`（1971 条）、`gtex_check.csv`（727 条，680 条有 GTEx 值）、`step3_report.md`（计数与指标摘要 + Top 20 表）。所有输出均已在 WSL 真实数据运行中生成。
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
| GTEx（step1）接入 | 2026-12-22 已生成机器可读结果；12-28 已接入独立共表达校验层，不并入评分，实施与结果见 §7.1/§6.8 |
| r 为 NaN 但 significant=True 时污染 r_prod（statsmodels 缺失的降级场景） | 评分加 `pd.notna` 双重防护（合成验证 T-e 覆盖） |
| `to_markdown` 依赖 tabulate（WSL 未必有） | 改 `to_string` |

## 3. 验证（2026-12-25，Mac 合成数据）

- `py_compile` 通过。
- 合成 mini step2 结果（2 数据集 × 4 组，含多 tissue 后缀、NaN+significant 降级形态、白名单外文件）+ mini 预测文件 → 手算期望逐项断言：白名单/EXCLUDED 过滤、对数与去重、`tanh(Σ|r_prod|)+W_SUP×n+W_CON×consistency` 总分逐位对上手算（3.326697 精确一致）、NaN 防护组不计入、无匹配零分、锚点/核心基因标记互斥性（DDB2=锚点底物、TGFBR3=核心一致基因）、高信心筛选、核心交集文件、报告计数与 5 个输出文件齐全，全过。
- WSL 首轮、二轮和三轮结果分别见 §4、§6.1–6.5、§6.6；首轮窄口径锚点为 0 的原因见 §4 第 2 条。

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

- 二轮 728 条中，85 条包含 GSE28422 支持；其中 **50 条只有 GSE25941 与 GSE28422 两个肌肉数据集支持**，按正确组织归属只有 1 个组织，不应满足跨组织门槛。
- 仅将 GSE28422 改为 muscle 的离线敏感性重算得到 **716 条**：原结果保留 676、移除 52，另有 40 条因组织代表值和一致性变化而进入。
- 上述第一、第二优先级关系全部保留；RPS6KA5–CDKN1A 仍因组织一致性 2/3 被排除；p53 高信心 1 条和核心基因交集 8 条均不变。
- 716 仅是敏感性估计，已被第三轮实际结果 727 替代；二轮 728 也不再作为最终高信心名单。
- **12-26 补充核验**：对全部 18 个数据集逐一核对 SOFT series 元数据，发现误标不止 GSE28422——**GSE5086 与 GSE38718 同为骨骼肌（rectus abdominis / biceps brachii），此前也误标为脑**；已随 §5.4 一并修正。三处同时修正后，上述 716（仅修 GSE28422 的估计）不再适用，第三轮实际结果为 727 条，见 §6.6。

### 6.6 三轮全量结果与当前结论（2026-12-26 20:00）

日志：`aging_analysis/step3_results/logs/step3_20261226_200043.log`。三处组织映射修正已生效；可评分对、supported、p53 底物对总数和核心基因对总数均不变，变化仅来自组织级筛选。

| 指标 | 三轮结果 |
|---|---:|
| 非自磷酸化高信心 | **727**（二轮 728，净减 1；716 敏感性估计作废） |
| 自磷酸化达到组织门槛 | 390 |
| p53 底物对 | 77，supported 63；高信心仍为 LATS2–CDKN1A S146 1 条 |
| 衰老核心基因对 | 83；其中高信心 8 条，仍为 4 个关系 |

- 727 条位点记录对应 **393 个唯一激酶–底物关系**、623 个位点、95 个激酶和 264 个底物；160 个多位点关系贡献 494 行（67.9%），不能解释为 727 个独立调控关系。
- 705 条仅有 2 个组织支持，667 条仅有 2 组支持；455 条（62.6%）的全部支持仍只来自 GSE65219 与 GSE71620。名单可用于候选筛选，但多数证据仍偏弱。
- 第一优先级不变：**LATS2–CDKN1A S146** 与 **RPS6KA5–HMGN1 S7/S21/S25**，均为 4 组、3 组织、零冲突。
- **PDK2–PDHA1 S232/S293/S300 退出高信心**：修正后 3 组支持全部属于肌肉，`n_supported_tissue=1`，不再满足跨组织门槛。
- **MARK1–MAPT** 7 个位点仍保留（3 组、2 组织、零冲突）；RPS6KA5–CDKN1A 与 CAMK2G–PLEC 仍因组织一致性 2/3 被排除。

当前最稳健的候选仍是 **LATS2–CDKN1A** 与 **RPS6KA5–HMGN1**，其次是 **MARK1–MAPT**。这些均为"模型预测 + GEO 表达相关证据"，不是实验验证或因果证明。

### 6.7 三轮名单的分层结构与核心层（2026-12-26 深度分析）

727 条应按三层读，不宜平铺：

| 层 | 定义 | 行数 | 说明 |
|---|---|---:|---|
| **核心层** | `n_supported_tissue ≥ 3` | 22 行 / **13 个唯一关系** | 全部零冲突、组织一致性 1.0 |
| 中间层 | 2 组织 + ≥3 组 | **38 行** | 多为 blood+brain |
| 长尾层 | 2 组织 + 仅 2 组 | **667 行** | 其中 455 行只靠 GSE65219+GSE71620 两个数据集；跨组织为真但每个组织单数据集无复现，定位为候选池 |

组织组合构成：blood+brain 524、brain+muscle 135、blood+muscle 46、blood+brain+muscle 22。brain 侧只有 GSE71620 一个数据集，blood+brain 组合的脑侧永远无复现；若未来按 step2 计划 §5 候选清单补充脑数据集，该批次成色会重估。

核心层 13 个关系（22 个位点行）：

| 关系 | 位点 | probability | 组/组织 | total_score |
|---|---|---:|---:|---:|
| LATS2–CDKN1A | S146 | 0.630 | 4/3 | 3.691 |
| RPS6KA5–HMGN1 | S7/S21/S25 | 0.934–0.955 | 4/3 | 3.630 |
| MAPK1–SMAD1 | S187/S195/S206/S214 | 0.777–0.998 | 3/3 | 3.035 |
| MAPK1–CREM | S293 | 0.715 | 3/3 | 3.044 |
| RPS6KA5–FOXO1 | T24 | 0.535 | 3/3 | 2.992 |
| CDK5–AKIRIN2 | S18/S21 | 0.514–0.522 | 3/3 | 2.932 |
| STK25–CCM2 | S384 | 0.998 | 3/3 | 2.907 |
| MTOR–PSME3 | S247 | 0.630 | 3/3 | 2.905 |
| ROCK1–VIM | S39/S72/S73 | 0.816–0.993 | 3/3 | 2.893 |
| MAPK1–PLA2G4A | S505 | 0.879 | 3/3 | 2.874 |
| MAP2K1–SNCA | S87 | 0.623 | 3/3 | 2.864 |
| PRKCZ–ADARB1 | S211/S216 | 0.999 | 3/3 | 2.849 |
| LATS2–AMOTL2 | S159 | 0.999 | 3/3 | 2.836 |

注：LRRK2–PTS（4 组/2 组织但 2 冲突、一致 0.5）按组织口径在核心层之外；STK25–YWHAZ 5 组 4 冲突、一致 0.2，反向证据占优，应作为"衰老中调控翻转"另案观察，不入正向名单。

三轮清除的假跨组织证据以 PDK2–PDHA1 为例证：其二轮 3 组支持（GSE25941 + GSE38718 + GSE28422）在错误映射下伪装成 2 组织（38718 误标脑），修正后 1 组织被正确清除——这是组织映射修正生效的直接验证。同理被清除/降级的还有 RPS6KA5–CDKN1A（组织一致 2/3，PBMC 组 −0.218 反向）与 CAMK2G–PLEC（2/3）。

**LATS2–CDKN1A S146 是全表唯一"三重认证"关系**：3 组织零冲突 ∩ p53 底物宽口径 ∩ 衰老核心基因集，同时是核心交集高信心 8 行中唯一的 3 组织关系（其余 TGFBR1–TGFBR3、YES1–LPP、FGR–LPP 均 2 组织）。若最终只报一个预测结果，为 LATS2 → CDKN1A S146（Hippo 激酶 → p21）。

关系级激酶分布头名（CDK6 23 底物、CSNK2A2 22、CDK5 21、PRKACA 18）的证据组织几乎全为 blood+brain——反映"激酶与底物在两大高表达数据集中共表达"，非衰老特异证据，解读时不作为发现。

### 6.8 第四轮运行：GTEx 校验与证据分层（2026-12-28 15:29）

日志：`aging_analysis/step3_results/logs/step3_20261228_152929.log`。原评分、高信心门槛及 727 条完整名单均不变；新增输出为严格名单 **60**（核心层 22 + 中间层 38）、长尾候选池 **667**、组织方向冲突 **1971**。

GTEx 输入 2,021,054 行，映射后 1,146,760 行，聚合为 136,565 个激酶–底物基因–组织单元（35,440 对）。727 个高信心位点行中 **680（93.5%）有 GTEx r 且与 GEO 证据组织存在交集**；GTEx r 中位数 0.123，正值占 65.1%，激酶名无需额外别名规范化。

- **实际覆盖限制**：step1 的 30 个组织按文件名排序只到 `Heart_Left_Ventricle`；本次可用于 step3 的组织类只有 blood（EBV 淋巴母细胞）、brain（13 个脑区）、breast、intestine（2 个结肠部位）。不含 `Whole_Blood`、肌肉、肝脏和皮肤，故 680 的覆盖率不能解释为全部 GEO 组织均获验证；核心层 13 关系均只有 blood/brain 两类与 GEO 重叠，muscle 应记 NA（该限制已于 2026-12-29 补算 20 组织后解除，见 §6.10）。
- 首次运行发现同组织类多个亚组织被 `drop_duplicates` 任意取首条；已改为按组织类对 r 与校正 p 取中位数并重跑。该改动只影响 GTEx 独立证据列，不影响 GEO 评分与名单。
- 主结果 LATS2–CDKN1A 的 GTEx r 为 blood **0.240**、brain **0.602**，共表达方向支持；RPS6KA5–HMGN1 为 0.061/−0.033，正交支持较弱。13 个核心关系逐项数值已回填 `docs/geo_step3_核心关系文献复核.md`。

### 6.9 中间层明细与冲突表摘要（2026-12-29 补，离线汇总自第四轮输出）

- 中间层 38 行去重为 **16 个关系**，头部（多为 blood+brain）：

| 关系 | 位点 | prob 最大 | 组数 | total_score |
|---|---|---:|---:|---:|
| LRRK2–PTS | S19 | 0.809 | 4 | 3.357 |
| MARK1–MAPT | S235/S575/S579/S610/S622/S641/S673 | 0.998 | 3 | 3.048 |
| MKNK2–PLEC | S4642 | 0.993 | 3 | 3.031 |
| TRPM7–ANXA1 | S5 | 1.000 | 3 | 2.942 |
| PDGFRB–LGALS3 | Y79/Y107/Y118 | 0.549 | 3 | 2.891 |
| MAPK1–MCTS1 | T81 | 0.975 | 3 | 2.822 |
| MAPK13–LEF1 | S132/S166/S200/T155/T265 | 0.524 | 3 | 2.793 |
| PDGFRB–MYLK | 9 个 Y 位点 | 0.532 | 3 | 2.708 |

其余：PDGFRB–ANXA1、MYLK–VIM、MAPK13–ETS1/HTRA2、MTOR–LARP1、LYN–SDCBP、CDK7–SRC、STK17B–ATN1。

- `conflict_pairs.csv` 1971 行（**1060 个关系**）：冲突组数分布 1 组 1302 行 / 2 组 621 / 3 组 45 / 4 组 3；2 组织 1883 行、3 组织 88 行；组织一致性中位数 0.5。
- 冲突位点最多的关系：CDK5–RBL2（13 位点）、CSNK2A2–MDC1 与 ERBB2–RET（各 12）。
- 头部冲突对：STK25–YWHAZ（5 组 4 冲突、一致 0.33）与 **MTOR–LATS2 S172/S446（4 组 4 冲突、一致 0）**——后者与 mTOR 负向抑制 LATS2 的已知方向一致，属"关系可信但方向冲突"的典型，冲突表是观察名单而非黑名单，不能仅凭一致性剔除。

### 6.10 第五轮运行：GTEx 组织扩展与重跑（2026-12-29 11:50）

补跑 step1 剩余 20 个组织（`Kidney_Cortex` … `Whole_Blood`，含 Muscle_Skeletal、Whole_Blood、Liver、Skin），脚本 `aging_analysis/gtex/run_gtex_extra_tissues.py`，日志 `gtex/logs/gtex_extra_20261229_112817.log`。产物 `gtex_correlation_results_extra.csv`（1,363,612 行 × 12 列，20 组织，各组织有效结果 62k–70k，显著 939,660 即 68.9%）；中间文件 `gtex/data/extra/`（raw 1.45 GB、matrix 386 MB）可删，已 gitignore。

- 顺带修一处路径 bug：`gtex/aging_analysis_step1_gtex.py` 的 `PROJECT_ROOT` 只上溯两级，脚本移入 `gtex/` 后解析成 `.../aging_analysis`；改为三级 dirname（1 行）。`load_local_gtex_expression()` 加 `tissues=None` 形参（4 行），支持只补算指定组织、复用缓存映射。
- step3 侧 `GTEX_FILE` 改为 `GTEX_FILES` 列表、`attach_gtex_evidence()` 合并多文件后重跑（日志 `step3_20261229_115046.log`）：GTEx 输入 3,384,666 行 → 映射 1,613,744 行 → 272,681 个激酶–基因–组织单元（35,586 对）。
- 名单与评分不变：高信心 727、严格 60、候选池 667、冲突 1971 行、自磷酸化组织级 390、p53 底物 77（supported 63）。
- 校验列覆盖：727 行中 680（93.5%）仍有证据组织交集，r 中位数 0.107（原 0.123），正值占 69.5%（原 65.1%）；非空数 blood 677、brain 680、muscle 659、liver 652、skin 680、kidney 680。**核心层 22 行全部拿到 blood+brain+muscle 三组织值**（原 muscle 全为 NA）。
- 口径提醒：`blood` 类现为 EBV 淋巴母细胞 + Whole_Blood 两亚组织的中位数，二者常方向相反，部分关系血侧 r 明显回落（如 LATS2–CDKN1A 0.240→−0.008）。

核心 13 关系 GTEx r（关系级中位数）：

| 关系 | blood | brain | muscle | liver |
|---|---:|---:|---:|---:|
| LATS2–CDKN1A S146 | −0.008 | 0.602 | 0.254 | 0.268 |
| RPS6KA5–HMGN1 S7/S21/S25 | 0.056 | −0.033 | −0.101 | −0.158 |
| MAPK1–CREM S293 | −0.224 | 0.014 | −0.042 | 0.189 |
| MAPK1–SMAD1 4 位点 | 0.232 | 0.120 | 0.238 | 0.449 |
| RPS6KA5–FOXO1 T24 | 0.454 | 0.318 | 0.238 | 0.220 |
| CDK5–AKIRIN2 S18/S21 | −0.093 | 0.566 | 0.261 | 0.017 |
| STK25–CCM2 S384 | −0.082 | 0.736 | 0.594 | 0.307 |
| MTOR–PSME3 S247 | 0.441 | 0.553 | 0.654 | 0.779 |
| ROCK1–VIM S39/S72/S73 | 0.013 | 0.432 | 0.312 | −0.005 |
| MAPK1–PLA2G4A S505 | 0.275 | −0.310 | −0.216 | −0.019 |
| MAP2K1–SNCA S87 | 0.071 | 0.798 | −0.182 | 0.101 |
| PRKCZ–ADARB1 S211/S216 | −0.074 | 0.825 | 0.257 | −0.147 |
| LATS2–AMOTL2 S159 | 0.042 | 0.127 | 0.118 | 0.520 |

- LATS2–CDKN1A 在脑（0.602）、肌（0.254）、肝（0.268）同向，血侧因 Whole_Blood −0.256 与 EBV +0.240 相反而近似 0 → 主结果的肌肉侧正交支持已补齐，血侧不可用。
- 肌肉侧正向的还有 MTOR–PSME3（0.654）、STK25–CCM2（0.594）、ROCK1–VIM（0.312）、CDK5–AKIRIN2（0.261）、PRKCZ–ADARB1（0.257）、MAPK1–SMAD1（0.238）、RPS6KA5–FOXO1（0.238）；反向的是 MAPK1–PLA2G4A（−0.216）、MAP2K1–SNCA（−0.182）、RPS6KA5–HMGN1（−0.101）。
- RPS6KA5–HMGN1 四组织皆弱或负，是核心层正交支持最差的一个；共表达强弱仍不改变文献等级。

## 7. 待办计划（2026-12-26 定稿，按优先级）

7.1–7.3 已于 2026-12-28 实施并完成 WSL 真实数据验证，结果见 §6.8；7.5 三项于 2026-12-29 全部完成（GTEx 组织扩展见 §6.10）；7.4 维持暂缓。

### 7.1 GTEx 共表达校验层（数据已具备，优先做）

目的：对定稿名单（尤其核心层 13 关系）做正交证据校验——GEO 说"这对的激酶/底物表达随年龄同向变化"，GTEx 回答"这对在正常组织里是否本来就共表达"。两者语义不同，**只做独立证据列，不并入 total_score**。

已具备（12-26 核实，`aging_analysis/gtex/gtex_correlation_results.csv`，WSL）：
- 2,021,054 行 × 12 列（kinase, substrate_epsd, position, probability, tissue, kinase_gencode, substrate_gencode, correlation, p_value, p_value_adj, significant, n_samples），30 组织 × 74,942 对；由 step1 于 12-22 从预测 Top 100,000 生成（覆盖全部 prob≥0.5 输入空间）。12-29 补算其余 20 组织得 `gtex_correlation_results_extra.csv`（1,363,612 行、含 Whole_Blood/Muscle_Skeletal/Liver/Skin）。
- 需要注意的接入细节：
  1. **激酶名空间**：step1 过了 `KinaseNamer.canonical()`（376→375，STLK3 无命中），与 step3 直接使用的预测列名可能有少量不一致；实测（12-28 第四轮）别名修正 0 个，`KinaseNamer.load()` 对齐后直接命中；
  2. **位点与亚组织重复**：同一关系的基因级相关会随位点展开，同一组织类也可能含多个 GTEx 亚组织；接入时按 激酶-底物基因-组织类 聚合，r 与校正 p 取中位数；
  3. **significant 语义弱**：组织内 FDR<0.05 达 68.5%（1,384,016/2,021,054），正常组织共表达本来就普遍——只用连续 r 值做校验，不设二值门槛；
  4. **组织对接**：GTEx 组织名映射到 step3 组织类；12-28 输入只命中 blood/brain/breast/intestine 四类，12-29 补跑 20 组织后已加入 Whole_Blood、Muscle_Skeletal、Liver、Skin，详见 §6.10；
  5. **覆盖范围**：step1 仅取预测 Top 100,000，原按文件名排序只取前 30 个组织；12-29 已补足其余 20 组织，核心层 13 关系的 blood/brain/muscle 均为实测值。

实施方案：step3 增加独立校验函数——输入定稿名单 + GTEx 结果文件，输出每对的对应组织 GTEx r/p 补列与 `gtex_check` 报告文件；不动评分。

- **12-28 已实施并完成真实数据验证**：`aging_analysis_step3_comprehensive.py` 新增 `attach_gtex_evidence()` 并接入 `write_outputs`/`main`（`KinaseNamer.load()` 对齐激酶名）。输出 `gtex_check.csv`（高信心对 + `gtex_r::<组织>`/`gtex_p::<组织>` + `n_gtex_tissue`/`gtex_r_median`/`n_geo_gtex_overlap`），报告追加 GTEx 节；GTEX_FILE 缺失时告警跳过。只使用连续 r，不设显著性二值门槛，不并入 total_score。同一组织类的多个亚组织按 r 与校正 p 的中位数聚合；实际命中数、组织覆盖和运行日志见 §6.8、§6.10。GTEX_FILES 支持主结果 + 扩展结果两个文件合并读取。

### 7.2 关系级汇总与文献复核（2026-12-28 已完成，不改代码）

- 核心层经结果表重算为 **22 行、13 个关系**，旧文“14 个关系”为计数错误，已全部修正。
- 已输出并更新 `docs/geo_step3_核心关系文献复核.md`：逐关系列出位点、probability、blood/brain/muscle 的数据集与 r_prod、GTEx 实际 r（无覆盖记 NA）、文献等级和原始来源。
- 文献分层：**A 类 4 个**（LATS2–CDKN1A、MAPK1–SMAD1、MAPK1–PLA2G4A、LATS2–AMOTL2）；**B 类 3 个**（RPS6KA5–HMGN1、STK25–CCM2、ROCK1–VIM）；其余 6 个未找到可信直接证据。
- LATS2–CDKN1A S146 有 UV 条件下 LATS2 直接磷酸化的精确文献（PMID 23886938），仍是最强主结果；但已知文献命中不等于衰老语境验证。
- `gtex_check.csv` 已于 12-28 生成，13 个核心关系的 blood/brain GTEx r 已回填文献复核表；muscle 原记 NA，12-29 补算后改为实测值（§6.10），不使用 GEO 值代替。
- 12-29 编号核对后 B 类建议改判：RPS6KA5–HMGN1、ROCK1–VIM 升 A（依据见 §7.5 第 3 条），STK25–CCM2 维持 B。

### 7.3 评分口径遗留问题（2026-12-28 实施方案并已实施）

1. **保留完整名单，另拆证据层**：`high_confidence_aging_pairs.csv` 保持原完整口径和总分排序，避免破坏兼容；新增 `high_confidence_strict.csv`（高信心且 `n_supported≥3`，即核心层+中间层）与 `high_confidence_candidate_pool.csv`（高信心但仅 2 组支持的长尾层），报告分别计数。
2. **total_score 不改公式**：继续按组计分，保持三轮结果可比；严格名单另按 `n_supported_tissue` 降序、`n_conflict` 升序、`n_supported` 降序、`total_score` 降序排列，让证据广度优先于分数，不把新权重混入现有结果。
3. **新增组织方向冲突表**：输出 `conflict_pairs.csv`，纳入非自磷酸化、`n_supported_tissue≥2`、`n_conflict>0` 且 `consistency_tissue<1` 的对；该表包含组织代表方向不一致者，即使部分仍通过高信心门槛也保留在冲突表中。按组织数、冲突数、组支持数和总分排序，报告写数量。

以上只新增分层与冲突输出，不修改既有评分、门槛、GTEx 校验或三轮全量文件口径。

- **12-28 已实施并完成真实数据验证**：`write_outputs()` 新增 `strict_conf`、`candidate_pool`、`conflicts` 三个子集及对应 CSV；`high_confidence_aging_pairs.csv` 口径与排序不变。实际输出严格名单 **60**、长尾候选池 **667**、冲突表 **1971**；`py_compile` 通过，第四轮日志见 §6.8。

### 7.4 暂缓项（维持现状）

- **GSE61260 维持排除**：12-26 已核实远端 RAW.tar（582,041,600 B，134 个 CEL）；原始文件名虽提供 GSM 映射，但标准化矩阵列序仍无法据此证明，定论需完整下载 + 按作者方法（oligo RMA）重算逐列比对，成本高收益低，暂不做。
- **补充脑数据集**：step2 计划 §5 候选清单中的 GSE33000/GSE15745 等脑系列若未来加入 step2，blood+brain 组合（524 对）的脑侧将有复现来源；属于 step2 扩展，不阻塞 step3 当前结论。

### 7.5 原三项待办（2026-12-29 全部完成）

1. **GTEx 组织扩展（已完成）**：step1 原按文件名排序只取前 30 个组织，被截掉的 Muscle_Skeletal/Whole_Blood/Liver/Skin 恰是 GEO 证据最强的组织。12-29 用 `gtex/run_gtex_extra_tissues.py` 补算其余 20 组织并重跑 step3，核心层 22 行补齐 blood/brain/muscle/liver 实测值，详见 §6.10。
2. **p53 锚点收口（已完成）**：40 个锚点候选对全阈值评分，输出 `step3_results/anchor_calibration_lowprob.csv`。`probability≥0.5` 下 0 对；`≥0.1` 时 14 对、其中仅 1 对 supported≥1；全阈值 40 对中 8 对 supported≥1，**全部是 ATM–CDKN1A**（S146/S153/S130/T57/S145/S98/S114/S160，均 n_supported=3、2 组织、组织一致 0.5）；CHEK1/CHEK2/ATR 的 CDKN1A/BAX 位点 supported 全为 0。结论：不弃用锚点校验，改写为"MIN_PROB=0.5 下锚点无行；低阈值下唯一可校准轴为 ATM–CDKN1A，模型把该轴 8 个位点打在 0.0004–0.19（最高 S146 0.1909），属系统性低估而非数据无信号"。
3. **B 类关系编号核对（已完成，建议升 A）**：用 UniProt 真实序列 + 自写 Needleman–Wunsch 全局比对 + 项目内已知位点库三方核对。
   - HMGN1：人 P05114（100 aa）/鼠 P18608（96 aa），95 个对齐对 → 鼠 S7↔人 S8、鼠 S20↔人 S21、鼠 S24↔人 S25；人编号 S7 为人特异插入的丝氨酸。但位点库以人编号收录 MSK1→S7、S21、S25（RegPhos），同工酶与编号问题解除（RegPhos 属推算型来源，弱于 PhosphoSitePlus 实验证据）。
   - VIM：人 P08670 与鼠 P20152 均 466 aa、比对无 gap，鼠 38Y/39S、71R/72S 与人同位同残基——经典"Ser38/Ser71"属其他物种/旧编号体系，人编号即 S39/S72。位点库以 PSP 收录 **ROCK1→S72**；S39 收录 Akt1、PAK_group、MAPKAPK2，S73 收录 PKACA、AurB，均无 ROCK1。
   - 结论：RPS6KA5–HMGN1 升 **A**（三个候选位点均有人编号 MSK1 收录）；ROCK1–VIM 关系级升 **A**，但精确只在 S72，S39/S73 属未收录的扩展位点；STK25–CCM2 维持 B。

## 8. 扩展层语境覆盖补充运行（2026-12-31 已完成）

- **背景**：step3 评分输入是模型预测对（probability ≥ 0.5）；信号网络扩展层的观测已知关系边（18,737 条，见 `docs/site_expansion_network_plan.md` §3.5）约 6,800 条不在其中，GEO 位点级证据覆盖率仅 49.8%。
- **做法**：`aging_analysis/aging_analysis_step3_extension.py` 读 `extension_edges.csv.gz`，跳过 `FAMILY_*` 与旧评分已覆盖的 39,028 对，直接复用本脚本的 `load_step2_results` 与 `score_pairs`，数据集分组、`r_prod`、一致性、总分权重与主流程完全一致。
- **结果**：待补充 7,162 对，底物可映射 3,384 对 → `step3_results/kinase_substrate_aging_scores_ext.csv`；supported ≥1 组 1,453 对，其中支撑 ≥2 且组织一致 ≥0.7 的 160 对（主结果同口径 1,402/39,028）；最高分位点均为自磷酸化边（MAPKAPK2-T338、MAPK1-T185、SRC-Y216）。
- **覆盖提升**：可评分口径（有 `geo_total_score` 的边占比，与 `extension_summary.json` 同一定义）49.8% → **67.9%**；其中新增获组织支持 1,453 对。接入后非核心边覆盖 0.498、核心重合边 0.781。
- **接入（已完成）**：`network/build_extension_layer.py` 的 `geo_evidence()` 合并主评分与补充评分（同一 (激酶, 位点) 以主评分为准），`extension_summary.json` 的 `geo_edge_coverage` 已更新为 **0.6787**。
