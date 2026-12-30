# AlphaFold Kinome 对照：计划与记录

- 日期：2026-12-18
- 输入：AlphaFold Database FTP `annotations/AlphaFold_Kinome/`（2026-12-10 发布）
- 状态：P0–P3 已于 2026-12-18 完成 WSL 实跑与结果记录；后续 AFK 数据利用方案待核证，未实施。

## 数据源

AlphaFold Kinome（AFK）：Google DeepMind 的 AF3 衍生模型（Basu et al., "Structure-based prediction of kinase signalling across evolution"，bioRxiv 2026-12-10，与 Francis Crick Institute / Paul Nurse 实验室合作）。对每个实验观测的 S/T 磷酸化位点，将激酶 + 全长底物 + Mg²⁺/ADP 辅因子一起做 3D 结构建模，输出该生物体全部 S/T 激酶的校准磷酸化概率排序。六物种共约 1.55 亿条激酶-位点预测，公开发布于 AlphaFold Database（**CC BY-NC 4.0，禁商用**；模型权重不公开）。

论文口径数字（人类）：372 个活性 S/T 激酶上，留出位点真激酶**中位秩 12**（湿实验室肽库筛选为 33）；Very High trust 层中位秩 5；裂变酵母零样本（约 10 亿年分化）中位秩 4。论文自报优于肽库筛选与领先序列模型。

FTP 文件（human，本对照用）：

| 文件 | 大小 | 内容 |
|---|---|---|
| `afk_phosphosite_kinase_prediction_score.csv` | 1,587,501,608 B（1.5 GB） | 每行一个位点：`substrate_accession`（UniProt）/ `unp_residue_number`（1-based）/ `unp_residue_name`（S/T）/ `kinase_scores`（JSON，该生物体全部激酶的校准概率）/ `site_prediction_confidence`（ETD@10）/ `confidence_classification`（very low–very high 五档） |
| `afk_predicted_kinase_metadata.csv` | 25,017 B | 372 个激酶：accession / name / group / family |

位点源 = UniProtKB + EPSD 实验观测 S/T 位点（与本图同源）。FTP 含全量未过滤矩阵（网站仅展示 rank≤10）。

## 与本项目的关系

任务与本模型完全同构：给定观测磷酸化位点、对全部激酶排序、含冷启动激酶。AFK 是纯结构路线（3D 对接契合度）的最强代表，与本模型（图 + ESM + 检索谱 + KL motif）路线独立——第五个外部基准，也是唯一一个 SOTA 级正面对手。映射比前四个基准干净：`substrate_accession` 即 UniProt 号、`unp_residue_number` 1-based，经仓内 `mapping_epsd_to_gene.csv` 反查直连 EPSD 位点。

覆盖预估（本地实测）：图 S/T 位点 9,804 个中 7,193 个在 EPSD→UniProt 映射域内；AFK 372 激酶经 HGNC 表映射进图 294 个。真实命中率以 AFK 实际位点集为准，P1 跑完出数。

结构先验轮（docs/structure_reference.md，st≈0）与 AFK 的关系补注：本图实验证明 AlphaFold 结构特征用于**位点可及性**（池内判别）无信号；AFK 把结构用于**激酶-底物对的 3D 交互建模**（另一条路）拿到了中位秩 12。两者合起来说明结构信息的价值在对接契合度而非位点展示度——本对照即"图+ESM+检索谱+KL vs 3D 对接"的正面测试。

## 计划

**P0 下载脚本**
- 新增 `data_prep/download_afk.py`：断点续传 + 大小校验（1,587,501,608 B）+ 激酶元数据（25,017 B），落 `origin_data/afk/`（gitignore，原始数据不进仓）。脚本生成后由用户在 WSL 执行。

**P1 AFK 矩阵构建（物理限制）**
- 读 1.5 GB CSV（pandas + JSON 列逐行解析，conda 解释器），`substrate_accession` + `unp_residue_number` → EPSD 位点（`mapping_epsd_to_gene.csv` 反查 + 位置对位；同 acc 多 EPSD 时取命中者）；`kinase_scores` 的激酶 accession → HGNC → 图节点（与 SAGEPhos/DARKIN 同链路）。
- 输出 `origin_data/afk_scores.npz`（稀疏或半稠密存储：定位位点 × 映射激酶的校准概率矩阵 + 位点/激键名）与 `origin_data/afk_site_map.csv`。单脚本 `data_prep/build_afk_matrix.py`，与 KinoPlex 轮同款。

**P2 对照打分（两种口径）**
- **口径 A 同池 macro AP 对撞（主）**：复用 DARKIN 完整候选口径——同一实验注释候选池（6,996 位点、330 激酶）上，AFK 校准概率与模型分数各算逐激酶 AP，输出对照表（本模型 0.609 已在案）。暗激酶切片、冷启动切片单列；AFK 的 confidence_classification 可作分层列。
- **口径 B 逐对一致性（辅）**：图内全部可定位 S/T 位点 × 294 映射激酶（约 210 万对）上两种方法的秩相关（Spearman，逐位点）与 Top-K 重叠；输出 `comparison/afk_agreement.csv`（逐位点相关分布）。
- 扩展 `comparison/score_full_data.py` 增 `map_afk` / `eval_afk`；现有四数据集流程不变。输出 `comparison/afk_eval_metrics.csv` 与 `comparison/afk_per_kinase.csv`。
- 中位秩口径（论文报 12）：在 DARKIN 正例对上算两种方法把真激酶排在第几，直接对话论文数字。

**P3 分析与记录**
- 结果写入本文档；内部口径（训练层切片、与图训练边重叠率）只进文档不进输出文件。
- 日志只报计数与指标；注释、日志、输出不出现划分类字样。

**WSL 运行顺序**

1. `python3 data_prep/download_afk.py`（用户执行，1.5 GB，断点续传）
2. `~/miniconda3/bin/python data_prep/build_afk_matrix.py`（读 CSV 用 conda 侧 pyarrow/pandas）
3. `python3 comparison/score_full_data.py`（五数据集一次出全）

每步执行后立即在"改动记录"追加：时间、确切命令、关键输出、产物路径与校验值。

## 许可注意

AFK 数据为 **CC BY-NC 4.0（非商用）**。学术对照与论文引用不受影响；若本项目衍生成果涉及商业用途，引用 AFK 数字时须注明许可差异。

## 对照结果（2026-12-18 WSL 真跑，checkpoint best_joint_model_trans_20261208_165902）

AFK 定位：6,693 图位点、294 激酶映射进图（363 中）。同池对照 = DARKIN 完整候选口径（6,996 位点、实验注释正例），两方法同正例同池各算逐激酶 AP 与逐对"真激酶在候选激酶中的秩"（后者即 AFK 论文口径方向）。日志 `logs/full_eval_20261218_174521.log`，逐激酶 `comparison/afk_per_kinase.csv`、汇总 `afk_eval_metrics.csv`、逐位点一致性 `afk_agreement.csv`。

**主表（264 个双方法共覆盖激酶）**

| 切片 | n | 模型 macro AP | AFK macro AP | 模型胜 | 真激酶中位秩（模型 / AFK） |
|---|---|---|---|---|---|
| 全部 | 264 | **0.597** | 0.236 | 205/264 | **1.0** / 4.0 |
| train 层 | 190 | **0.766** | 0.232 | 181/190 | 1.0 / 9.5 |
| 冷启动 val+test | 74 | 0.162 | **0.245** | 24/74 | 11.5 / **3.0** |
| 冷启动 × 暗 | 24 | 0.187 | 0.179 | 10/24 | —（平手） |
| 暗 / 亮 | 67 / 197 | 0.536 / 0.618 | 0.157 / 0.262 | — | 暗：2 / 16 |
| 富底物 n_pos≥50 | 38 | **0.786** | 0.348 | 32/38 | — |

Top 命中率：全部切片模型 Top1 0.568 / Top10 0.827，AFK 0.261 / 0.719；冷启动切片 AFK 反超（Top1 0.181 vs 0.065，Top10 0.509 vs 0.403）。

**结论（按重要性）**

1. **总体与暗激酶：本模型显著占优。** macro AP 2.5 倍于 AFK（0.597 vs 0.236），暗激酶切片 3.4 倍（0.536 vs 0.157），真激酶中位秩 1 vs 4（暗 2 vs 16）。AFK 未覆盖位点按最低分处理的口径折损很小（正例未覆盖率 226/8,595 = 2.6%）。
2. **冷启动切片：AFK 反超**（0.245 vs 0.162，中位秩 3.0 vs 11.5，Top1 0.181 vs 0.065）——纯结构路线对无训练边的激酶零样本起效，正是本项目核心缺口所在；冷启动 × 暗激酶 24 个两者打平（0.187 vs 0.179）。
3. **AFK 救回了本模型的已知盲区激酶**（与 CoPheeKSA/DARKIN 轮诊断一致）：CDK9 0.299 vs 0.028、MAPK7 0.309 vs 0.034、MAPKAPK2 0.314 vs 0.100、PAK1 0.198 vs 0.083、VRK1 0.163 vs 0.041、DYRK2 0.139 vs 0.012、NEK6 0.103 vs 0.039；NEK1 两者皆差。与 11-27 诊断闭环：盲区根因是冷激酶信息缺失，结构建模恰好补上。
4. **两方法相互一致性低**（逐位点 Spearman 均值 0.169、Top1 一致率 0.256、Top5 重叠 0.295）——与 KinoPlex 轮同款模式（0.09）；在实验注释裁决下总体站在本模型一侧。
5. AFK 的 ETD@10 置信分档在本任务上几乎无区分度（各档 Spearman 0.12–0.19），其置信体系为位点检测口径设计、不迁移到激酶归属。
6. 论文中位秩 12 与本对照不可直接比（其留出位点集 + 372 激酶全排序；此处 DARKIN 池 + 264 激酶），方向一致。

**可借鉴点（未执行，待定）**：AFK 分数作为冷启动激酶的补充信号——(a) 决策层混合（冷启动激酶用秩平均/AFK 兜底，不重训、许可最干净）；(b) 门控先验注入（afk_profile [412,11826]，仿 KL 的 afk_gate，需重训；覆盖 6,693 位点 × 294 激酶，未覆盖处 gate×0 不贡献）。注意 CC BY-NC 4.0：学术路线可行，商用衍生受限。

## 决策层兜底实施说明（待实施）

只在模型出分之后的最终排序环节融合 AFK，不重训、不改特征与 step1–3；仅使用 AFK 公开发布的预计算分数表，不涉及其模型权重，许可最干净。

**输入**
- 我方逐位点–激酶分数、AFK 校准概率（`origin_data/afk_scores.npz` + `afk_site_map.csv`）。
- 冷启动激酶名单：按训练图中有无该激酶的边预先确定（对应对照里的 val+test 74 个），不使用预测分数动态判定。

**规则**
1. 尺度对齐：在**同一位点内的候选激酶集合**上，分别把两套分数转为秩分位（0–1），不直接相加原始概率。
2. 分层权重：非冷启动激酶维持我方分数；冷启动激酶采用融合分，默认两边分位各半。保守变体为仅在 AFK 排名明显更靠前时提权，不整体交给 AFK（冷启动 × 暗激酶一档两者打平，替换无额外收益）。
3. 平滑变体（可选）：按激酶训练边数连续调节 AFK 权重，边越少占比越高，避免冷/热硬切分。
4. 边界处理：AFK 未覆盖的位点或激酶（正例未覆盖率约 2.6%）回退我方分数，不按 0 分拉低。

**验证口径**
复用 DARKIN 同池与 `comparison/afk_eval_metrics.csv` 的指标：冷启动切片 macro AP 0.162、中位秩 11.5 应明显向 AFK 的 0.245、3.0 靠拢，同时全部切片 0.597 与 train 层 0.766 不下降。融合权重与"提权还是替换"先用现有分数表离线试几档确定，无需重跑训练。

## 改动记录

- 2026-12-18 17:45–17:46（P2 打分）：`/usr/bin/python3 comparison/score_full_data.py`（缺省 checkpoint 12-08）。AFK 位点 6,693/6,693、激酶 294/363 映射；五数据集一次出全（CoPheeKSA / SAGEPhos / DARKIN / KinoPlex 行与 12-18 上午逐位一致，无回归）。产物 `comparison/afk_eval_metrics.csv`（2,183 B）、`afk_per_kinase.csv`（34,432 B）、`afk_agreement.csv`（497,156 B，6,693 位点）。日志 `logs/full_eval_20261218_174521.log`。结果分析见上节。
- 2026-12-18 17:33（P0 完成）：两个 CSV 落盘，主表 1,587,501,608 B（与期望一致）、元数据 25,017 B。全程约 80 分钟，靠单连接续传跑完。
- 2026-12-18 17:43（P1 跑通）：`~/miniconda3/bin/python -u data_prep/build_afk_matrix.py`，17 s。
  - 修 bug：元数据真实列名是 `kinase_accession` / `kinase_group` / `kinase_family`，脚本按 `accession` / `group` / `family` 取会 AttributeError，已改三处（`load_kinases`）。
  - 结果：图内 S/T 位点 7,000，AFK 激酶映射 363/372；读 211,888 行，定位 6,693 位点（95.6%）、**重复位点 0**；矩阵 (6693, 363) float32，**零 NaN**、值域 0.0028–0.7588；置信度分档 very high 1,952 / high 1,518 / medium 1,593 / low 1,209 / very low 421。
  - 产物：`origin_data/afk_scores.npz`（7,094,213 B）、`origin_data/afk_site_map.csv`（360,543 B，6,693 行）。
- 2026-12-18 16:10–17:05（P0 下载实测，未改代码）：多次中断重连，脚本逻辑正常，瓶颈在网络。
  - 连通性：`ftp.ebi.ac.uk` → `193.62.193.165`（hl-xfer-public.ebi.ac.uk），RTT 平均 255 ms（233–305），**丢包 5%（20 包丢 1）**；服务端 `Accept-Ranges: bytes`，支持续传。
  - 单连接实测：0.88 MB/s（16:33 最好窗口）→ 0.27 MB/s（16:40）→ 57 KB/s（16:53）→ 70 KB/s（17:00）。波动近 15 倍，符合丢包限制的 TCP 特征。
  - 并行实测：16:31 六路合计 0.5–0.7 MB/s（不如单路）；16:56 四路/八路**瞬间失败（0 字节，rc≠0）**，服务端拒绝并发。Zenodo 那套多段 Range 并行在这里不成立。
  - WSL 写 `/mnt/d` vs 写 ext4 无明显差别；`net.core.rmem_max`=4 MB、`tcp_rmem` 上限 32 MB，非本地缓冲区瓶颈；Windows 宿主侧 HTTPS 451 KB/s、HTTP 116 KB/s，不比 WSL 快。
  - 现状：`.part` 已 181,888,120 B（11.5%），断点续传有效；按 100 KB/s 估剩余约 4 小时，按 400 KB/s 约 1 小时。
  - 结论：无镜像可用（仅 EMBL-EBI 托管）。本地唯一可试的杠杆是换 BBR 拥塞控制（`tcp_bbr.ko` 在内核模块目录，需 sudo `modprobe` + `sysctl`），CUBIC 在 5% 丢包下被压到几十 KB/s。其余只能单连接挂机或走代理。
- 2026-12-18：P0–P2 代码完成，未运行。新增 `data_prep/download_afk.py`、`data_prep/build_afk_matrix.py`；扩展 `comparison/score_full_data.py` 的 `map_afk` / `eval_afk`；原始文件与 NPZ 已加入 gitignore。同池对照保留 DARKIN 全部候选位点，AFK 未覆盖分数按最低分处理；冷启动结果只写日志。

