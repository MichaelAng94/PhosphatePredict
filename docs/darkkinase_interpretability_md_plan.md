# 可解释性、暗激酶通路机制与分子动力学：计划与记录

- 日期：2026-12-30
- 定位：投稿补强主线。在已定稿模型与 4.4M 全量预测之上，补三类分析——(1) 模型可解释性归因、(2) 综合筛选暗激酶的通路与机制分析、(3) 关键激酶–底物对的分子动力学（MD）验证。不改 step1–4 的评分与输出、不重训、不动现有 checkpoint；新脚本全部落在独立目录，新产物不覆盖既有文件。
- 目标：把工作从"预测模型 + 系统基准"升级到"可解释的方法 + 有机制支撑的生物学发现"，支撑第一梯队期刊（Science Signaling / Molecular Systems Biology / Nature Chemical Biology 等）投稿。
- 状态：计划成文，未实施。

---

## 0. 背景与动机

现有资产已足够支撑"方法 + 基准"的叙事：模型（异构 HGT + 全局 Transformer，融合全长蛋白 ESMC、位点 motif 窗口、检索谱，以及 KL motif / KinoPlex 结构可及性 / 家族原型三个门控先验）在 CoPheeKSA（AUROC 0.978）、SAGEPhos（0.949）、DARKIN（macro AP 0.609，为论文最优 SaProt 的 3.4×）上全面领先，且做过跨注释库零记忆泛化验证。但第一梯队期刊的审稿人会追问三个现有叙事回答不了的问题：

1. **"模型为什么这样预测？"** —— 门控先验（`retrieval_gate` / `kl_gate` / `struct_gate` / `bilinear_gate` / `prior_weight`）已能指示训练终点各信号源的信任度，但缺少**逐预测的可归因解释**：一个具体激酶–位点对的分数，主要由哪种信号（图结构 / 蛋白序列嵌入 / motif 匹配 / 结构 / 检索近邻）驱动。
2. **"预测出了什么新东西？"** —— 现有应用层（GEO 老化、GTEx 共表达、SenNet 肺单核、`geo_step3` 文献复核）已能对若干关系给证据分层，但缺少**专门针对暗激酶的系统性机制梳理**。暗激酶（understudied kinase）正是本项目的差异化所在，也是 DARKIN / AFK / Johnson 2023 等顶刊工作的共同焦点。
3. **"预测的生化可塑性有物理基础吗？"** —— `structure_reference.md` 已证明结构特征用于**位点可及性**（池内判别）无信号（`st≈0`），但结构信息用于**激酶–底物对的 3D 交互建模**是另一条路（AFK 的中位秩 12 即此路线）。MD 模拟正好在"对接契合度/构象稳定"层面为筛选出的关键预测提供独立物理证据。

三项工作相互咬合：可解释性 → 选出"预测置信度高且解释可靠"的暗激酶候选 → 通路机制分析收敛出关键关系 → MD 对关键激酶–底物对做结构层面验证。

---

## 1. 输入资产（本计划复用，均已在仓）

| 资产 | 路径 / 位置 | 用途 |
|---|---|---|
| 定稿模型 | `model/best_joint_model_trans_20261208_165902.pt`（12-08 基线，当前缺省） | 打分与可解释性；结构先验版 `...20261217...pt` 仅作对照 |
| 全量预测 | `prediction/kinase_substrate_predictions.csv`（4,446,576 对；376 激酶 × 11,826 位点） | 候选池；暗激酶筛选主源 |
| 高置信 / 新预测 | `prediction/kinase_substrate_high_conf.csv`（≥0.7，29,735 对）、`novel_high_confidence.csv`（≥0.9 且 UniProt 无记录，10,897 行） | 机制分析候选 |
| 暗激酶标注 | `comparison/darkin/Curated_557_kinase_dataset.csv` 的 `IDG_dark`（映射暗激酶 75 个） | 暗激酶名单 |
| 门控先验矩阵 | `origin_data/kinase_library_scores.npy`（KL）、`origin_data/kinoplex_accessibility.npy`（结构）、检索谱（训练脚本内构造） | 可解释性归因的输入项 |
| 结构数据 | KinoPlex atlas（`origin_data/kinoplex/*.feather`，AlphaFold 结构特征）、AFK 结构预测（`origin_data/afk_scores.npz` + `afk_site_map.csv`） | MD 初始结构来源 |
| 应用层证据 | `aging_analysis/`（GEO+GTEx）、`docs/geo_step3_核心关系文献复核.md`（A/B/D 文献等级）、SenNet（`sennet_step4_修正计划.md`） | 通路机制整合的证据层 |
| 文献挖掘 | `prediction/litmining_results.csv`、`pubtator_cache.json` | 机制分析的文献自动化初筛 |

---

## 2. 模块 A：模型可解释性归因

### 2.1 目标与口径

对模型打分做**逐对可解释性**，回答"某一激酶–位点预测分数由哪条信号通路贡献"。总分在 `interaction_logits` 中是可加的：

```
out = main_logits
    + bilinear_gate · bi                 # 双线性因子分解
    + prior_weight · family_prior        # 家族原型先验
    + retrieval_gate · retrieval_profile # 检索谱（ESM 近邻底物谱）
    + kl_gate · kl_profile               # KL motif 百分位
    + struct_gate · struct_access        # 结构可及性
```

由于每个分支是**标量 gate × 非参数张量**的直通道，天然可做加性分解归因——这是本模型相对黑箱 GNN 的可解释性优势，应作为方法卖点，而非事后补丁。

### 2.2 方法

1. **全局归因（gate 层面）**：复核各 gate 的训练终点值与方向（`retrieval_gate` / `kl_gate` / `struct_gate` / `bilinear_gate` / `prior_weight`），说明模型最终信任哪种信号；结合 `kl_dark_benchmark` 与各先验消融（`structure_reference.md` 的 st≈0、`kinase_library_plan.md` 的 kl 对照）给出"哪些信号真正在起作用"的结论。
2. **逐对归因（分数分解）**：对候选对，把 `out` 拆成上列 6 项分量，归一化后给出该对的信号构成（如"该预测 70% 由 KL motif 驱动、20% 由检索谱、10% 由交互 MLP"）。
3. **特征归因（MLP 内部）**：对 `interaction_mlp` 用梯度类归因（Integrated Gradients / attention 权重），定位位点窗口与激酶嵌入中贡献最大的维度；配合 motif 窗口可视化（中心 15-mer 各位置 PSSM 偏好）。
4. **案例归因**：在暗激酶与已知强激酶（PRKACA / MAPK3 / CSNK2A1 等）上各挑若干对，展示"强 motif 激酶靠 motif、暗激酶靠检索谱/图结构"的差异化机制——这正是 `2026-12-19` 日报观察到的"预测偏向强 motif 激酶"的结构性解释。

### 2.3 脚本与输出

| 文件（新增，独立目录 `interpretability/`） | 动作 |
|---|---|
| `interpretability/gate_summary.py` | 读 checkpoint 的 gate 标量 + 各先验矩阵，输出 gate 终点值、方向与消融对照表 |
| `interpretability/score_decompose.py` | 对指定激酶–位点对做 6 项加性分解，输出逐对分量表 |
| `interpretability/feature_attribution.py` | 对 `interaction_mlp` 做梯度归因 + 窗口可视化 |
| 输出 | `interpretability/results/gate_summary.csv`、`score_decomposition.csv`、`attribution_*.png` |

### 2.4 验收指标

- gate 层面：各先验 gate 符号与量级，及其与对应消融实验结论的一致性（如 `st≈0` ↔ `struct_gate≈0`）。
- 逐对层面：归因分解的数值稳定性（同对多次计算方差）；暗激酶 vs 强激酶的信号构成差异是否可清晰讲述。
- 可解释性结论能直接支撑"暗激酶靠什么预测"的叙事。

---

## 3. 模块 B：暗激酶的通路与机制分析

### 3.1 目标

从全量预测中**综合筛选**若干暗激酶，对其预测的新底物/新位点做通路整合与机制梳理，产出"可讲述、可检验"的生物学故事（而非逐激酶罗列指标）。

### 3.2 暗激酶筛选（综合打分，非单一阈值）

候选来源 = 75 个映射暗激酶（`IDG_dark`）。逐激酶综合排序维度：

1. **预测质量**：该暗激酶在 DARKIN 完整候选口径下的逐激酶 AP（`darkin_macro_ap.csv`）、高置信预测数量（≥0.7 / ≥0.9）、novel 预测占比。
2. **可解释性**（模块 A 输出）：该激酶的预测是否由可靠信号驱动（避免纯 motif 捷径）。
3. **通路可落地性**：预测底物是否落在已有证据层（GEO 老化 / GTEx 共表达 / SenNet / 文献等级 A 或 B）覆盖的范围内，便于机制整合。
4. **领域价值**：是否属已知盲区激酶（如 CDK9、MAPK7、MAPKAPK2、PAK1、VRK1、DYRK2、NEK6、NEK1——`afk_plan.md` 诊断的 AFK 能救回的盲区，与本模型互补的那批）。

> 现有盲区激酶线索（`afk_plan.md`）：CDK9、MAPK7、MAPKAPK2、PAK1、VRK1、DYRK2、NEK6 是"AFK 结构路线反超、本模型较弱"的冷启动盲区；本模块应优先纳入这些"模型已给出新预测但需机制支撑"的暗激酶，而非只看高分。

### 3.3 通路与机制分析流程

对筛选出的每个暗激酶（建议 2–3 个，宁精勿滥）：

1. **预测底物集**：取该激酶 top 预测位点（按 probability 排序 + novelty 过滤），确定待分析底物集合。
2. **通路定位**：底物映射到通路（KEGG / Reactome / WikiPathways），看是否聚集在可讲述的功能模块（如 DNA 损伤、细胞周期、代谢、信号转导）。
3. **证据分层整合**：对每个候选激酶–底物关系，叠加既有证据层——
   - 文献等级（A/B/D，复用 `geo_step3_核心关系文献复核.md` 的口径与 PubMed/PMC 链接）；
   - GEO 老化 / GTEx 共表达（`aging_analysis/` 产物，区分支持/不支持/反向）；
   - SenNet 肺单核表达支持（如适用）。
4. **机制叙事**：把"预测 + 证据"收敛成 1 段可检验的机制假说，明确写出"预测了什么新关系、现有证据支持到哪一级、还差什么实验"。
5. **可检验性清单**：每个关系给出一条最低成本的验证建议（点突变 / 激酶抑制实验 / 磷酸化位点突变），作为投稿的"下一步实验"章节素材。

### 3.4 脚本与输出

| 文件（新增，独立目录 `mechanism/`） | 动作 |
|---|---|
| `mechanism/select_dark_kinases.py` | 按 3.2 四维综合打分，输出暗激酶排序表 + 推荐名单 |
| `mechanism/build_substrate_sets.py` | 提取选中激酶的 top 预测底物集 + novelty 标注 |
| `mechanism/pathway_enrich.py` | 通路富集与功能模块定位 |
| `mechanism/evidence_merge.py` | 叠加文献等级 / GEO / GTEx / SenNet，输出逐关系证据表 |
| 输出 | `mechanism/results/dark_kinase_ranking.csv`、`selected_*.csv`、`evidence_table.csv`、`mechanism_story.md` |

### 3.5 验收指标

- 至少产出 2–3 个暗激酶的完整机制叙事（预测 → 通路 → 证据 → 假说 → 验证建议）。
- 每个叙事的证据等级清晰可核（引用链接到 PubMed/PMC/DOI/PhosphoSitePlus）。
- 明确区分"再发现已知关系"与"新预测"，不把 D 类证据包装成已知机制。

---

## 4. 模块 C：分子动力学（MD）模拟

### 4.1 目标与定位

对模块 B 筛选出的关键激酶–底物对（1–2 对），做**激酶–底物复合物**的 MD 模拟，提供独立于统计模型的结构层面证据：磷酸化位点是否落在激酶催化口袋的可及范围内、结合是否构象稳定、motif 匹配是否有结构基础。**定位是"机制佐证"，不是"展示性模拟"**——MD 结论须直接服务模块 B 的机制假说。

> 承接 `structure_reference.md` 的结论：结构特征用于位点可及性无信号，但用于激酶–底物 3D 交互建模（对接契合度）是有效路线。本模块走后者。

### 4.2 结构来源与准备

1. **激酶结构**：AlphaFold 预测结构（KinoPlex atlas 覆盖 20,502 UniProt；AFK 已做激酶+底物+Mg²⁺/ADP 的 3D 建模，`afk_plan.md` 记录其路线）。优先复用 AFK 的复合物建模结果作为初始结构。
2. **底物/位点定位**：把目标磷酸化位点（UniProt + 位置 + 15-mer）映射到结构，确认位点在序列与结构上的位置。
3. **复合物构建**：无现成复合物结构时，用对接（激酶催化口袋 + 底物肽）生成初始构象；候选肽取位点中心 15-mer 或更长窗口。

### 4.3 MD 流程

| 阶段 | 内容 |
|---|---|
| 体系搭建 | 加氢、溶剂化（TIP3P 等）、加离子（NaCl 至生理浓度）、力场（AMBER ff19SB/ff14SB 或 CHARMM36m，配对应蛋白力场） |
| 平衡 | 能量最小化 → NVT 升温 → NPT 平衡（控制温度/压力） |
| 生产模拟 | 时长按需（短 50–100 ns 初筛 → 长 200 ns+ 对选定对），记录轨迹 |
| 分析 | RMSD/RMSF（整体与催化域稳定）、激酶–底物接触/氢键/盐桥持久性、磷酸化位点到催化残基（如 Lys/Asp 催化环）的距离分布、底物构象稳定性、结合自由能（MM-PBSA/GBSA 初估） |

本机已有 GROMACS（`gmx mdrun`，`2026-11-29` 日报记录其曾运行），默认走 GROMACS；若用 AMBER/OpenMM 另议。GPU 功耗上限沿用 350 W 设置（`structure_reference.md`，重启需重设）。

### 4.4 脚本与输出

| 文件（新增，独立目录 `md_simulation/`） | 动作 |
|---|---|
| `md_simulation/prepare_system.sh`（或 `.py`） | 结构准备 + 体系搭建，输出 GROMACS 拓扑 |
| `md_simulation/run_md.sh` | 平衡 + 生产模拟（参数化，接 GPU） |
| `md_simulation/analyze_md.py` | RMSD/RMSF/接触/距离/MM-PBSA 分析，输出图与表 |
| 输出 | `md_simulation/results/*.xtc/.tpr/.log`（大文件 gitignore）、`analysis_summary.csv`、`md_figures/*.png` |

### 4.5 验收指标

- 模拟体系稳定（RMSD 收敛、无异常崩溃）。
- 关键结论可陈述：目标位点是否处于催化口袋可及范围、结合是否稳定、与 motif 偏好是否一致。
- MD 结论与模块 B 的机制假说相互印证或明确指出分歧（分歧同样有价值，如实报告）。

---

## 5. 实施顺序

1. **A1** 全局 gate 归因（无需新训练，先做，最快出结论）。
2. **A2/A3** 逐对分解与特征归因（复用 A1 的 gate 结论）。
3. **B1** 暗激酶综合筛选（依赖 A1 的可解释性维度 → 产出候选名单）。
4. **B2/B3** 选中暗激酶的通路 + 证据整合（产出机制叙事）。
5. **C1** MD 结构准备与体系搭建（依赖 B2 选定的关键激酶–底物对）。
6. **C2** MD 生产模拟与 C3 分析（可与 B3 的证据整合并行）。
7. **汇总** 把 A/B/C 结果回写本文档"结果"节，形成投稿素材。

模块间依赖：C 依赖 B 的选对；B 依赖 A 的归因维度；A 完全独立。可先并行启动 A1 与 B1（B1 暂用预测质量+通路可落地性先行粗筛，A1 出结果后再精筛）。

---

## 6. 暂缓项

- 位点扩充（57 万级）与信号网络图谱（`site_expansion_network_plan.md`，独立主线，不与本计划耦合）。
- 细胞层面激酶活性推断（`cell_activity_plan.md`，独立应用层）。
- AFK 决策层兜底实施（`afk_plan.md` 待实施项，若 MD/机制需要冷启动激酶结构兜底可复用其分数表）。
- 湿实验验证（点突变/抑制实验只出"建议清单"，不在本项目执行）。

---

## 7. 留痕规则（沿用项目既有约定）

1. **命令即记录**：任何改变状态的命令执行后立刻写进"改动记录"，写确切命令与关键输出。
2. **数值即证据**：指标、时长、行数、校验值一律贴实测值并注明来源文件/日志；推算值标"推算"。
3. **日志不删**：`interpretability/`、`mechanism/`、`md_simulation/` 各自日志/产物用时间戳命名，不覆盖。
4. **负结果也记**：归因无信号、MD 不稳定、机制无文献支持等负结果如实记录，不做选择性呈现。
5. **口径变更单列**：改阈值、改筛选维度、改模拟参数时记清"改前 → 改后 → 影响"。
6. **本文件是该主线的唯一账本**：三模块进展汇总于此，不散落临时笔记。

---

## 8. 改动记录

（待实施后逐条追加）
