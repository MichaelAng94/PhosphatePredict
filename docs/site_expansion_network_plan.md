# 位点扩充至 57 万级与信号网络图谱：计划

- 日期：2026-12-30
- 目标：把可预测位点从当前图内约 1 万扩到 57 万级，重建图与逐位点先验并重训；在此之上整合多层证据与组织/细胞语境，产出可查询的信号网络图谱。
- 范围：独立主线。不改 step1–4 的评分与输出；旧 checkpoint 和新 checkpoint 分开存档；不安装新依赖。
- 状态：计划完成，未实施。

## 1. 位点来源与规模

| 来源 | 内容 | 用途 |
|---|---|---|
| `origin_data/kinoplex/phosphocompetent_ST.csv` | 448,654 个结构可磷酸化 S/T 位点（MOESM5 S2a+S2b，FDR≤0.05） | 主扩充集 |
| MOESM5 S2c（Tyr 64,563） | 结构可磷酸化 Y 位点 | 视模型定性范围决定是否纳入（当前模型为 S/T） |
| KinoPlex structural atlas（1,757,808 位点 × 210 列） | 位点序列、结构特征、UniProt 与位置 | 位点标识、窗口、结构先验 |
| EPSD / PSP / Curated_557、KinoPlex 高置信归属（约 25 万）、AFK 高分边 | 激酶–位点关系 | 新图边来源，按证据等级分层 |

口径说明：论文报告约 56.7 万结构可磷酸化残基，本地已有 S/T 448,654 + Y 64,563 = 513,217；P0 核对补充表阈值定义后确定最终位点集（目标 57 万级，以 S/T 为主）。

## 2. 技术路线：复用位点特征，重建图与先验

位点输入特征**无需更换**：`site.x` 是全长底物蛋白 ESMC 表示，`site.window` 是局部序列窗口，均为序列衍生，可对新位点计算。真正需要重做的是三件事：

1. **扩图**（`graph/build_joint_graph.py`）
   - 新位点以 `UniProt_位置` 对齐项目命名，带 ESMC + 窗口特征入图；对新增底物蛋白补跑 `origin_data/esmc_extractor.py` 与 `data_prep/add_motif_features.py`。
   - 边按来源分层接入：观测注释边 > KinoPlex 高置信归属 > AFK 高分边；家族节点与自磷酸化边规则不变。
   - 位点侧训练/验证/测试切分按位点组划分，避免同蛋白窗口重叠泄漏。

2. **重算逐位点先验矩阵**（形状由 `[K, ~1万]` 变为 `[K, ~57万]`）
   - `data_prep/build_kl_profile.py`：KL PSSM 百分位；参照系同步扩为 57 万位点。412 × 57 万 float32 约 0.94 GB，需确认内存与分块写盘。
   - `data_prep/build_struct_prior.py`：KinoPlex atlas 结构可及性，扩到全部新位点；atlas 未命中处按 0 处理。
   - `build_retrieval_profile()`（`train/train_hgt_trans.py` 内）：随新 `train_edge_index` 自动重建，依赖新图训练边。

3. **重训**（`train/train_hgt_trans.py`）
   - `kl_gate` / `retrieval_gate` / `struct_gate` 在新位点分布上重新校准；不复用旧门控值。
   - 图节点集合扩大后，HGT 消息传递与全局 Transformer 上下文同步更新。
   - 新 checkpoint 单独命名，不覆盖 12-08 基线；对照脚本通过参数切换 checkpoint。

## 3. 脚本与输出

| 文件 | 动作 |
|---|---|
| `data_prep/expand_site_universe.py`（新增） | 汇总 57 万级位点集、UniProt/位置对齐、窗口与 ESMC 覆盖检查、输出位点清单与边分层表 |
| `graph/build_joint_graph.py`（扩展） | 支持 `--site-universe` 生成扩充图，保留原图构建路径 |
| `data_prep/build_kl_profile.py`、`build_struct_prior.py`（扩展） | 支持扩充图与对应输出路径，不改打分语义 |
| `train/train_hgt_trans.py`（扩展） | 新图训练入口、位点侧切分、新 checkpoint 命名 |
| `comparison/score_full_data.py`（扩展） | 支持切换新 checkpoint；沿用现有五数据集流程 |

中间产物落 `origin_data/expanded/`（gitignore），不覆盖现有图与矩阵。

## 4. 验收指标

- 位点覆盖：57 万级位点中成功入图、有窗口、有 ESMC、有结构先验的比例；矩阵形状与内存占用。
- 回归：旧 checkpoint 在 DARKIN / SAGEPhos / CoPheeKSA / AFK 同池上的指标不变；新 checkpoint 在这些基准上不低于旧值。
- 位点侧冷启动：未见位点切片与已见位点切片分开报，作为本次扩充的核心新增指标。
- 激酶侧冷启动：沿用冷启动 × 暗激酶切片，确认扩位点未损害激酶侧泛化。

## 5. 信号网络图谱

在扩充后的模型之上组装三层内容：

1. **边与证据层**：节点 = 激酶 / 底物基因 / 位点；边 = 新模型概率，附 AFK 决策层兜底分数、KinoPlex 归属、KL 先验、文献等级（对应 `geo_step3_核心关系文献复核.md`）、GEO 老化与 GTEx 共表达、SenNet 表达支持。
2. **语境层**（差异化所在）：按组织/细胞类型对网络做表达过滤与重排，复用 GTEx 50 组织、GEO 老化队列、SenNet 肺单核；与 `docs/cell_activity_plan.md` 的细胞活性分数共用同一节点空间。AFK 与 KinoPlex 只给生化兼容性，不含这一层。
3. **交付形态**：静态网络文件（边表 CSV / GraphML）+ 轻量查询脚本（按激酶、底物、组织查子网与证据）。

新增脚本：`network/build_signal_network.py`（边表与证据合并）、`network/context_filter.py`（组织/细胞语境过滤）、`network/query_network.py`（查询）。产物落 `network/results/`。

## 6. 实施顺序

1. **P0 位点定稿**：核对 56.7 万口径与本地 513,217 的差额；确认 ESMC 提取所需蛋白数、算力与磁盘预算。
2. **P1 扩图**：生成位点清单、补特征、构建扩充图。
3. **P2 先验重算**：KL 与结构先验矩阵重建，校验形状、值域、零填充比例。
4. **P3 重训**：输出新 checkpoint 与位点侧/激酶侧切片指标；与旧值对比。
5. **P4 网络组装**：新模型分数 + 多层证据 → 边表；验收回归。
6. **P5 语境层与查询**：组织/细胞过滤脚本与查询脚本，完成图谱交付。

## 7. 暂缓项

Y 位点与酪氨酸激酶扩展；在线数据库与交互可视化；跨物种网络；K562 原始质谱处理。
