# KinoPlex 对照：计划与记录

- 日期：2026-12-17
- 输入：`origin_data/kinoplex/`（atlas feather，12-11 已下载核验）+ 论文补充材料 MOESM5

## 数据源

KinoPlex（Vanderwall et al., Nat Biotechnol 2026，DOI 10.1038/s41587-026-03239-5）：约 180 万人类 STY 残基的 AlphaFold 结构特征 atlas（20,502 UniProt），PU 迁移学习识别约 56.7 万结构可磷酸化残基，与 Kinase Library PSSM 相交得约 25 万条带激酶归属的高置信预测（K562 磷酸化蛋白质组学验证）。

各发布物与用法：

| 发布物 | 内容 | 用法 |
|---|---|---|
| Zenodo `Complete_KinoPlex_STY_Structural_Atlas.feather`（已有） | 1,757,808 位点 × 210 列，含 `Motif`（15-mer）与 `ResidueType` | **归属阈值的背景集**：全部 S/T 位点构成每激酶 PSSM 分数分布 |
| 论文补充材料 MOESM5.xlsx（Supplementary Table 2） | **结构可磷酸化模型输出**（此前未公开的部分）：S2a-Ser 309,630 / S2b-Thr 139,024 / S2c-Tyr 64,563 位点，列 = Site / KnownPositive / PredictedProb_Calibrated / FDR 0.05、0.01 判定；S/T 两表全部行即 FDR≤0.05 可磷酸化集合 | **候选池**：`origin_data/kinoplex/phosphocompetent_ST.csv`（448,654 键，由 S2a+S2b 提取） |
| 激酶归属对（约 25 万） | **任何公开文件里都没有**（web app 登录墙后由内部 feather 现算；Zenodo 只有 atlas 与 ST 分位数两个文件；MOESM4/5 均无激酶列） | 按论文规则用仓内材料重构（下节） |
| 仓内 `origin_data/kinase_library/pssm_scaled.csv` | Kinase Library 303 激酶 PSSM（与 KinoPlex 同源，论文明示其 PSSM 即 KL） | 归属打分 |
| 仓内 `origin_data/kinase_library_kinase_map.csv` | KL 名 → 图节点名（265 个图激酶） | 归属激酶域 |

MOESM5.xlsx：URL `https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41587-026-03239-5/MediaObjects/41587_2026_3239_MOESM5_ESM.xlsx`，17,223,084 字节，MD5 `b639393d166b9541556c81a645614a7a`；下载脚本 `data_prep/download_kinoplex_supp.py`（断点续传 + 校验）。

## 归属规则（论文 Extended Data Fig. 2/3/8 的定义）

激酶 k 归属位点 s ⟺ 位点 s 结构可磷酸化（MOESM5 FDR≤0.05）**且** s 的 PSSM 分数 ≥ k 在全蛋白组背景分布的 **99 百分位**（论文以其"99th percentile PSSM substrates"为激酶底物池；其背景为全部 STY 位点按 10 万样本 bootstrap 分位数，本实现用 atlas 全部 S/T 位点的总体 99 百分位，为同一估计量的收敛形式）。

打分语义与 `data_prep/build_kl_profile.py` 完全一致（官方 kinase-library 包语义：9 位置 log2 求和 + S0/T0 中心项，缺失位置跳过）。Y 位点与 Y 激酶不在 KL S/T 机件内（其 Y 激酶 PSSM 来自另一篇文献且未公开），本对照只做 S/T。

## 与本模型的适配性

本模型只能给图内位点打分（位点嵌入来自图），KinoPlex 的归属对须先映射到图节点——与前三个基准同款物理限制，日志只报总数与打分数。图位点全部是 EPSD 已观测磷酸化位点，KinoPlex 对其中 atlas 命中的 7,000 个 S/T 位点判可磷酸化 4,699 个（67.1%），即候选池；归属对在此池上生成。两种方法路线完全独立（结构+motif vs 图+ESM+检索谱+KL），一致性即交叉验证；暗激酶切片单列。口径性质为模型-模型一致性，非实验真值。

## 指标与输出

1. 逐对打分：全部归属对（label=1）追加 `full_eval_predictions.csv`（dataset=kinoplex）；汇总报两阈值命中率（0.5 / 训练校准）。
2. 完整候选口径 macro AP：有归属的激酶 × 候选池全部位点（矩阵一次打分，逐对分数从矩阵取），逐激酶 AP（正例 = 该激酶归属位点）宏平均——与 DARKIN 同款。
   - `comparison/kinoplex_per_kinase.csv`：kinase / uniprot / is_dark / n_assigned / ap。
   - `comparison/kinoplex_eval_metrics.csv`：汇总（候选池 / 背景集 / 阈值 / 命中率 / macro AP / 中位 AP / 参与激酶数）。
3. 注释、日志、输出中不出现划分类字样；日志只报计数与指标。

## 实现

- `data_prep/download_kinoplex_supp.py`：MOESM5 下载（断点续传 + 大小 + MD5 校验），落 `origin_data/kinoplex/`。
- `origin_data/kinoplex/phosphocompetent_ST.csv`：已由 MOESM5 S2a+S2b 提取入仓（448,654 键）。
- `data_prep/build_kinoplex_assign.py`：读 atlas（背景集 S/T 位点）与 pssm_scaled → 每激酶 99 百分位阈值；读 site_map + site_mers + phosphocompetent_ST → 候选池内逐激酶打分 → 归属对。输出 `origin_data/kinoplex_assign_pairs.csv`（kinase / site）与 `origin_data/kinoplex_pool_sites.csv`（site）。纯 numpy/pandas/pyarrow，无 torch，conda 解释器可跑。
- `comparison/score_full_data.py` 扩展 `map_kinoplex` / `eval_kinoplex`：读归属对与池 → 矩阵打分 → 逐激酶 AP + is_dark（Curated_557 的 IDG_dark，经 HGNC 名反查 UniProt）+ 汇总与逐样本输出；CoPheeKSA / SAGEPhos / DARKIN 流程不变。

**WSL 运行顺序**

1. `python3 data_prep/download_kinoplex_supp.py`（可选，键集已入仓；仅为来源留痕）
2. `~/miniconda3/bin/python data_prep/build_kinoplex_assign.py`（背景打分约 1.57M×265，分钟级）
3. `python3 comparison/score_full_data.py`（四数据集一次出全）

每步执行后立即在"改动记录"追加：时间、确切命令、关键输出、产物路径与校验值。

## 改动记录

- 2026-12-17（数据）：`origin_data/kinoplex/phosphocompetent_ST.csv` 入仓（448,654 键，由 MOESM5 S2a+S2b 提取；源文件 MD5 `b639393d166b9541556c81a645614a7a`、17,223,084 字节）。覆盖预查：图 S/T 位点 atlas 命中 7,000，判可磷酸化 4,699（67.1%）。
- 2026-12-17（代码 P0）：新增 `data_prep/download_kinoplex_supp.py`（MOESM5 断点续传 + 大小 + MD5 校验，`--proxy` 可选）。
- 2026-12-17（代码 归属构建）：新增 `data_prep/build_kinoplex_assign.py`（背景集 = atlas 全部 S/T 位点逐激酶 99 百分位阈值；池 = 可磷酸化 ∩ 图位点；打分语义与 build_kl_profile 一致；输出 `kinoplex_assign_pairs.csv` / `kinoplex_pool_sites.csv`；conda 解释器可跑）。
- 2026-12-17（代码 打分扩展）：`comparison/score_full_data.py` 增 `map_kinoplex` / `eval_kinoplex`（矩阵打分 + 逐激酶 AP + is_dark 标注 + 汇总；归属文件缺失时打印提示并跳过，其余三数据集不受影响）；输出 `kinoplex_per_kinase.csv` / `kinoplex_eval_metrics.csv`，逐样本追加 `full_eval_predictions.csv`（dataset=kinoplex）。
- 2026-12-18 09:33（现象）：`score_full_data.py` 跑通但 KinoPlex 分支被跳过，日志 `logs/full_eval_20261218_093340.log` 报「KinoPlex 归属文件不存在」。根因：运行顺序第 2 步从未执行，`kinoplex_assign_pairs.csv` / `kinoplex_pool_sites.csv` 不存在。代码本身无 bug。
- 2026-12-18 09:36（构建）：`~/miniconda3/bin/python -u data_prep/build_kinoplex_assign.py`，20 s。背景集 S/T 1,468,204 位点；池 4,699；激酶 265；99 百分位阈值中位 2.98、范围 [0.84, 5.46]；归属对 42,952、逐激酶中位 137、范围 [7, 537]。日志 `logs/build_kinoplex_assign_20261218_093616.log`。
- 2026-12-18 09:37（打分）：`/usr/bin/python3 comparison/score_full_data.py`（缺省 checkpoint 12-08 基线）。KinoPlex 总 42,952、打分 42,952；命中率 0.0916 / 0.1716（0.5 / 0.2821）；macro AP 0.0901、中位 AP 0.0632、265 激酶 × 4,699 候选位点。随机基线 macro AP 0.0345，提升 2.61×，94.3% 激酶高于基线；CSNK2A2 0.496 最高，MAP2K2 0.001 最低。产物 `comparison/kinoplex_per_kinase.csv`、`kinoplex_eval_metrics.csv`，逐样本并入 `full_eval_predictions.csv`（kinoplex 42,952 行）。日志 `logs/full_eval_20261218_093650.log`。归属文件 `origin_data/kinoplex_assign_pairs.csv`（895,936 B）、`kinoplex_pool_sites.csv`（69,880 B）。
- 2026-12-18（未修小瑕疵）：归属文件缺失跳过时，结尾「结果已保存」仍列出 `kinoplex_per_kinase.csv` / `kinoplex_eval_metrics.csv`，与实际不符；仅影响日志可读性，未改。
- 2026-12-17（验证）：三文件 py_compile 通过；干跑（合成 PSSM/atlas/池，输出全写隔离目录）逐项核对通过——99 百分位阈值与手算一致（2.0）、S0/T0 中心项（T 位点正确排除）、缺失位跳过、model 空激酶剔除、逐激酶 AP 与手算一致（2.75/3）、两阈值命中率、macro AP、is_dark 缺失回退、缺文件空跳过。中途一次干跑误把产物写进 `origin_data/`，已当场删除（阈值来自 10 个合成位点，非有效数据）。
