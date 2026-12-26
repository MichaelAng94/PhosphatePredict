# aging_analysis_step3_comprehensive.py 修改计划

> 对象：`aging_analysis/aging_analysis_step3_comprehensive.py`（2026-12-25 由 `aging_analysis/geo/aging_comprehensive_analysis.py` 移入并改名；原 1333 行试点版从未跑通）。
> 目标：把模型预测（376 激酶 × 11,826 位点）与 step2 的 19 个 GEO 衰老数据集基因~年龄相关性结果整合，为每个激酶-底物对打分，输出高信心「衰老相关激酶-底物对」。
> 上游：step2 `aging_analysis/geo/data/{GSE}_age_correlation.csv`（19 个数据集全基因级，结果解读见 `docs/geo_step2_修正计划.md` §1）。
> 状态：2026-12-26 三轮全量运行完成，三处组织映射修正已生效；最终高信心名单 727 条，结果见 §6.6。

## 1. 当前状态

- **2026-12-26 20:00 三轮全量运行完成**：预测 52310 对（prob≥0.5）→ EPSD 映射 2532 条 → 可评分 39028 对；supported≥1 组 17191；非自磷酸化高信心 **727**；自磷酸化组织级达标 390；p53 底物对 77（supported 63）；核心交集 83。日志 `step3_results/logs/step3_20261226_200043.log`。
- 当前输出已包含 GSE5086、GSE38718、GSE28422 三处 brain→muscle 修正，替代二轮 728 条及仅修 GSE28422 的 716 条敏感性估计。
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
| GTEx（step1）接入 | 重写时机器可读结果尚未接入；2026-12-22 已生成 `aging_analysis/gtex/gtex_correlation_results.csv`，当前 step3 仍未读取，实际状态见 §7.4 |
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

当前最稳健的候选仍是 **LATS2–CDKN1A** 与 **RPS6KA5–HMGN1**，其次是 **MARK1–MAPT**。这些均为“模型预测 + GEO 表达相关证据”，不是实验验证或因果证明。

## 7. 后续（按序）

1. 【已完成，12-26】三处组织映射修正及 WSL 三轮重跑完成，最终名单为 727 条；后续分析以 `step3_20261226_200043.log` 对应输出为准。
2. 对 §6.6 的优先关系做关系级汇总和文献复核，避免多位点重复占用候选名额。
3. 【已核实，12-26；仍维持排除】本地未下载 `GSE61260_RAW.tar`。NCBI `filelist.txt` 确认远端压缩包为 **582,041,600 B（约 555 MiB）**，含 134 个带 GSM 编号的原始 `CEL.gz`；SOFT 元数据注明表达值为 **Bioconductor `oligo` 的 log2 RMA 基因级结果**。这些原始文件名虽能提供 GSM 映射，但不能证明标准化矩阵 `Sample1…134` 的列序就是 GSM 顺序，因此 `EXCLUDED_DATASETS={'GSE61260'}` 暂不解除，第三轮结果未纳入该数据集。若要定论，需完整下载 RAW，对 134 个 CEL 按作者方法整体做 RMA，再按 GSM 与标准化矩阵逐列数值比对；仅下载压缩包或抽取单个 CEL 直接比较不足以验证。远端清单：`https://ftp.ncbi.nlm.nih.gov/geo/series/GSE61nnn/GSE61260/suppl/filelist.txt`。
4. 【数据已具备，尚未接入】GTEx 机器可读结果已存在于 `aging_analysis/gtex/gtex_correlation_results.csv`：2026-12-22 全量运行生成 **2,021,054 行 × 12 列**，覆盖 30 个组织、74,942 个进入表达匹配的预测对，其中组织内 BH-FDR<0.05 共 1,384,016 行；日志为 `aging_analysis/gtex/logs/aging_step1_gtex_20261222_144128.log`。因此不再是“等待补齐数据”，但当前三轮评分**未使用 GTEx**。该文件衡量的是组织内激酶–底物表达共相关，不是表达~年龄相关；若接入，应作为独立共表达证据，先按激酶–底物基因–组织去重（同一位点展开会重复相同相关系数），再单独定义权重，不能直接并入 GEO 的 `r_prod`。默认输入仍为预测 Top 100000 和按文件名排序的前 30 个组织，并非全量预测与全部 GTEx 组织。
