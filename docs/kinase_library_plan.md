# Kinase Library（KL）逐激酶 motif 分数接入计划

- 日期：2026-12-08
- 状态：**P0–P3、P5 已完成；P4 待训练。** 依据：12-08 CoPheeKSA 比对结果、Johnson et al.（Nature 2023，PMC9876800）Methods 原文、bzhanglab/CoPheeMap 仓库源码、本仓库 `model/hgt_transformer.py` 与 `train/train_hgt_trans.py` 现状
- 一句话：把 303 个 S/T 激酶的**体外实验 PSSM** 做成"激酶×位点"先验分数矩阵，仿照检索谱（`retrieval_profile`）的门控加性方式接入模型，补上目前完全缺失的"激酶侧 motif 匹配"信息。

## 一、动机（证据链）

1. **收益上限有直接证据。** 12-08 比对：train 层（已见激酶的新位点）AUROC **0.848**，低于 CoPheeKSA 论文"只用 motif"的 PSSM-only 基线 **0.907**。这个缺口就是逐激酶 motif 信息的价值。
2. **模型现状恰好缺这一块。** 位点侧有 motif 窗口（`site.window` + SiteMotifEncoder），激酶侧没有任何 motif 表示——只能靠 ESM 相似边间接借用近亲偏好。未见正样本里 73% 连"同家族训练激酶注释过该位点"都查不到（家族查表基线 test 层仅 0.64），排序靠的是特征泛化，motif 匹配正是缺的那一维。
3. **KL 对冷启动是安全的。** 分数来自 PSPA 体外肽阵列实验（纯化激酶 × 组合肽库），不依赖任何体内已知底物注释：(a) 暗激酶/测试激酶直接有分数；(b) 不构成对 test 边的标签泄漏。这是它优于 CoPheeKSA 仓库里"已知底物 PSSM"（`PSSM/Kinase_5+sub`，暗激酶缺失）的根本原因。
4. **覆盖初查（用 Table S7 表头逐名核对，P1 出精确数）。** 图内 376 个实激酶约 **238 个（63%）** 在 KL 内；38 个测试激酶约 **21 个**被覆盖，含重点案例 **CDK1、CDK9、PAK1**、DYRK1A、GSK3A、RPS6KB1、PRKCE、STLK3。未覆盖：8 个 Tyr 激酶（BTK、CSF1R、EPHA4、FGFR3、FGFR4、FLT4、ITK、NTRK2、SRMS 中的 Tyr 类）与 TAF1、LRRK1（KL 只测了 LRRK2）、WNK2、PDK3、PRKX、ULK3、TESK2、GUCY2D。位点侧：**S/T 位点 9,804 个可打分，Y 位点 2,022 个走缺失值**；另有 131 个位点窗口中心缺失。

## 二、数据源选择

| 来源 | 是什么 | 取舍 |
|---|---|---|
| **Johnson Supp Table 2（PSSM 矩阵）** | 303 个激酶的实验 PSSM | **采用（主路径）。** 可对图内全部 9,804 个 S/T 位点自行打分，覆盖完整、不依赖 ENSP 映射；代价是自己实现打分公式（见 P2） |
| CoPheeKSA Table S7（现成百分位，48MB txt） | 论文位点的 KL 百分位，行格式 `ENSG\|ENSP\|位置\|15-mer\|isoform` | 只覆盖论文自己的位点集，对不全图；**用于 P2 的交叉验证和 P5 的验证基准**（行 ID 与 CoPheeKSA 正负表同格式，可复用 `mapping_ensp_to_epsd.csv` 关联） |
| CoPheeKSA 仓库 `PSSM/Kinase_5+sub` | 用已知底物（≥5 个）构建的 PSSM | **不采用**：依赖已知底物注释，暗激酶缺失，与本项目目标冲突 |

KL 打分公式（Johnson Methods 原文）：位点各位置观测氨基酸的 PSSM 值连乘、按随机肽概率缩放；百分位 = 该位点分数在"同一激酶给参照磷酸化蛋白质组全部位点打分"的分布中的名次。**同一激酶内百分位与缩放常数无关**（对 ranking 无影响），自算时可省缩放；中心 S/T 的偏好比（S0/T0）要按原文处理。

## 三、总体方案

```
Johnson Supp Table 2 ──P1 命名映射──► KL名→图节点名
        │
data['site'].window（31-mer 中心 15-mer）
        └──P2 PSSM 连乘打分──► 激酶内百分位（参照系 = 图内 9,804 个 S/T 位点）
                ──► 中心化分数矩阵 [412, 11826]（origin_data/kinase_library_scores.npy，float32 ≈ 19MB）
                        ──P3 训练时仿检索谱注入──► out += kl_gate × kl_profile[k_idx, s_idx]
```

设计决策：

| 决策 | 选择 | 理由 |
|---|---|---|
| 注入方式 | **门控加性先验**，与 R1 检索谱同构（`interaction_logits` 第 253–256 行的注入点，第 4 个门控加性分支） | 非参数直通道、无过拟合面；gate 归零即完整回退；训练日志已有门控快照机制（`ret_gate`/`bil_gate`），加 `kl_gate` 即可监控 |
| 分数形式 | **中心化百分位：pct/100 − 0.5** | 缺失（Y 位点、Tyr/未映射激酶、36 个家族节点、131 个无窗口位点）填 0 → gate×0 自动无贡献，**不需要 mask 向量**；家族节点行恒为 0，对训练边只在 per-kinase 排序中是常数，无影响 |
| 百分位参照系 | **图内自己的位点集** | 自包含、与模型排序口径一致；对齐官方绝对百分位的需求交给 P5（直接用 Table S7） |
| 图文件 | **不改动** | `kl_profile` 与 `retrieval_profile` 一样是训练时注入的非参数张量，**不进 checkpoint、不进图文件**；旧 checkpoint 用新模型类加载时 `kl_gate` 缺失保持初始 0 → 分数与旧模型完全一致，天然可 A/B |
| 老结果可比性 | 同 seed=42、同划分、同选模口径（val Hits@10），**唯一差异 = KL 分支** | 与 12-04/12-07 的 Transformer 对照同一方法学 |

## 四、分阶段任务

### P0 数据获取（约 0.5h，Mac 即可）

- 下载 Johnson et al. 2023（DOI: 10.1038/s41586-022-05575-3）Supp Table 2（PSSM），可选再取 CoPheeKSA Table S7，存 `origin_data/kinase_library/`。
- **先确认表结构再写解析**：论文正文写"22 种氨基酸 × **9 个**替换位置"，而 Table S7 的 motif 列是 ±7 的 15-mer——PSSM 实际覆盖哪些位置以表为准，打分时按实际覆盖取窗口对应列，不按印象写死。核对激酶列数（论文口径 303）。

### P1 命名映射（约 1–2h，Mac）

- 生成 `origin_data/kinase_library_kinase_map.csv`，列 `kl_name, model, method, note`，沿用 `kinase_mapping_final.csv` 的格式与约定（model 空 = 不在图里，丢弃）。
- 大部分走 `kinase_alias_map.csv` 自动映射；**人工核对清单**（KinBase 名陷阱，已知必查项）：
  - `PDHK1`→图 **PDK1**、`PDHK4`→图 PDK4、`PDK1`→图 **PDPK1**（KL 三列都存在，恰好对应本项目两个撞名节点，必须逐一人工确认）
  - `P70S6K`/`P70S6KB`→RPS6KB1/RPS6KB2；`RSK2/3/4`、`P90RSK`（RPS6KA 家族四个成员的对位）；`MSK1/MSK2`→RPS6KA5/RPS6KA4；`DNAPK`→PRKDC；`AMPKA1/2`→PRKAA1/2；`ERK1/2`→MAPK3/MAPK1；`P38A/B/D/G`；`CAMK1A/B/D/G` 与 `CAMKK1/2`；`IKKA/B`→CHUK/IKBKB；`ASK1`→MAP3K5；`TAK1`→MAP3K7；`STLK3`→STK39（图内节点名是 STLK3）
- 验收：覆盖率报告（图内实激酶、train/val/test 分层、38 个测试激酶逐个标注），修正本计划的初查数字（238/376、21/38）。

### P2 打分脚本（约 2–3h，Mac 写、WSL 跑）

- 新建 `data_prep/build_kl_profile.py`：
  1. 从 `data['site'].window` 取中心 15-mer（31-mer 的第 8–22 位），编码对照 `add_motif_features.py`（0=填充/非标准，1..20=`ACDEFGHIKLMNPQRSTVWY`）；中心不是 S/T 的跳过。
  2. 按 PSSM 连乘打分（中心 S/T 用 S0/T0 偏好比），激酶内算百分位，中心化，组装 `[412, 11826]` float32 矩阵，落盘 `origin_data/kinase_library_scores.npy`。
- **交叉验证**：取若干 Table S7 与图共有的 (激酶, 位点)，比对自算百分位与官方百分位——同激酶内的**秩相关**应接近 1（绝对值允许系统差，参照系不同）。
- 验收：矩阵非零行/列统计；与 Table S7 的秩相关报告。

### P3 模型与训练脚本接入（约 1–2h，Mac 改）

- `model/hgt_transformer.py`：仿 `retrieval_gate`（198–205 行参数定义）加 `kl_gate`（`nn.Parameter(0.0)`，**不冻结**）与 `kl_profile=None` 属性；`interaction_logits` 检索谱注入点（253–256 行）后加同构的 `out += kl_gate * kl_profile[k_idx, s_idx]`。
- `train/train_hgt_trans.py`：`kl_gate` 加入 `CALIB_PARAM_NAMES`（211 行，进门控参数组用 gate_lr）与门控快照日志（239 行附近，加 `kl_gate` 字段）；启动时加载 npy 注入 `model.kl_profile`（1316 行附近，与检索谱注入并列）。
- `comparison/compare_with_ksa.py`：协议复现里同步注入（npy 存在时注入，gate 由 checkpoint 决定；旧 checkpoint 的 kl_gate=0 → 比对口径自动兼容）。
- 验收：`ast.parse` 语法检查；无 torch 干跑（现有替身方案）确认接线；日志快照出现 `kl`。

### P4 训练与评估（一轮 WSL 训练）

- 同 seed、同划分、同选模口径，唯一差异 = KL 分支。
- **内部对照**（12-07 定稿）：Link AUC 0.8943 / PR-AUC 0.7073 / F1 0.6593 / 全候选加权 AP 0.3278 / Macro-AP 0.1937 / 中位秩 482 / Hits@10 0.632。
- **外部对照**（`compare_with_ksa.py`）：test 层 0.900、train 层 0.848、val 层 0.893、未见正边合并 0.930。**成功标准：train 层 ≥ 0.907（追平论文 motif 基线）**；test 层任何提升都是净赚（论文没有这个口径）。
- 监控 `kl_gate` 轨迹：若单调走负（检索谱先例），说明模型嵌入已含该信息，按消融结果如实报告。

### P5 KL 作为暗激酶独立验证基准（约 1–2h，可与 P4 并行，不碰训练）

- 仿论文 Fig 3d：对 38 个测试激酶，比较"模型 top 预测位点 vs 随机位点"的 KL 官方百分位分布（用 Table S7，经 `mapping_ensp_to_epsd.csv` 关联到图位点）。
- 意义：不依赖已知底物注释的预测质量评估，正好补上稀疏激酶层（暗激酶所在层）无指标可看的短板；即使 P4 不做，这项也独立有价值。

## 五、WSL 待办汇总

```bash
# P2（打分，产出 npy）
python3 data_prep/build_kl_profile.py \
    --graph origin_data/joint_hetero_graph_motif.pt \
    --map  origin_data/kinase_library_kinase_map.csv \
    --out  origin_data/kinase_library_scores.npy

# P4（训练，唯一差异 = KL 分支）
python3 train/train_hgt_trans.py

# 外部比对
python3 comparison/compare_with_ksa.py

# P5（KL 暗激酶验证基准）
python3 comparison/kl_dark_benchmark.py
```

P0/P1/P3 在 Mac 本地即可；P2 的核对部分可用本地纯 Python 读图（已验证可行）。

## 九、完成记录（工作日报）

- **P0–P1（12-08 上午）**：Johnson Supp Table 2 落地 `origin_data/kinase_library/`（`table2_pssm.xlsx`、`pssm_scaled.csv`）；映射表 `kinase_library_kinase_map.csv`（303 行，265 个映射到图节点）。
- **P2–P3（12-08 下午）**：`data_prep/build_kl_profile.py` 产出 `kinase_library_scores.npy`；模型接入 `kl_gate`（`model/hgt_transformer.py`、`train/train_hgt_trans.py`、`comparison/compare_with_ksa.py`）。均未在 WSL 复核。
- **P5（12-08 下午）**：
  - 官方百分位表 = 论文 Supplementary Data 7（MOESM10 txt，48MB），已下载为 `origin_data/kinase_library/tableS7_kl_scores.txt`。
  - 实际格式：5 行 `#` 注释 + 1 空行 + 表头在第 8 行（1-based）；列 0–3 = 位点标识 / motif / 磷酸残基 / 中心 15-mer（小写中心），列 4 起 303 个激酶列，全部数值无缺失标记；行按 (ENSG|ENSP|位置|15-mer|isoform)。
  - 303 个激酶列名与 `kinase_library_kinase_map.csv` 的 kl_name **完全一致**（303/303），无需二次翻译。
  - 26,128 行数据、25,912 个唯一 15-mer；图位点按中心 15-mer 精确匹配覆盖 1,831 个 S/T 位点（占 S/T 位点 19.2%）——即每激酶候选池约 1,831 个位点。
  - `comparison/kl_dark_benchmark.py` 完成：对 38 个测试激酶，模型在 S7 覆盖位点上排名，top-N vs 全部候选的百分位对比（均值/中位/>90 占比 + 逐激酶 Welch t、总体配对 t）。待 WSL 运行。
  - 用 12-07 之前的 checkpoint（未接 KL 分支，kl_gate=0）评估无循环性；接 KL 后的 checkpoint 用本基准需注意循环性。

## 六、风险与回退

| 风险 | 应对 |
|---|---|
| `kl_gate` 学成负值（retrieval_gate 先例） | 无害：加性项归零即回到当前模型；消融如实报告 |
| KL 覆盖不足（实激酶约 63%、测试激酶约 55%） | 缺失填 0 对未覆盖激酶零影响；重点诊断案例 CDK1/CDK9/PAK1 全覆盖；TAF1、LRRK1 不在 KL 内，这两个的改进要从别的路径找 |
| in vitro ≠ in vivo（论文自己指出 KL 高分未必是体内底物） | KL 分数是排序特征不是标签；模型的其他分支（PPI、表达/网络语境）恰好负责 in vivo 那一半，两者互补 |
| PSSM 位置覆盖 / 打分公式细节拿不准 | P0 拿到表先写解析器，用论文自带示例（如 p53 S15 ↔ ATM）复算对照后再批量打分 |

## 七、待确认（2 项，均带推荐）

1. **注入方式**：推荐门控加性（同检索谱）；备选是把中心化分数拼进 `interaction_mlp` 的输入特征。推荐前者的理由：改动最小（模型约 5 行）、可归因、可无损回退。
2. **百分位参照系**：推荐图内位点集（自包含、与模型排序口径一致）；如后续要与论文绝对百分位对齐，在 P5 直接用 Table S7 官方值。

## 八、未验证与已知限制

- 覆盖数字（238/376、21/38）来自 Table S7 表头逐名初查，**以 P1 落地的映射表为准**。
- 打分公式未实测，P2 的 Table S7 交叉验证是唯一的正确性检验，排在批量打分之前。
- 效果无法承诺：收益集中在"KL 覆盖的冷启动激酶 + 已见激酶的新位点"，对 KL 之外的激酶无直接影响。
- 本计划不涉及图重建、不改 `.gitignore`、不动已有换行符约定；新文件一律 LF。
