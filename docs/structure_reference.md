# 结构可及性先验接入：计划与记录

- 日期：2026-12-10
- 来源：Vanderwall et al., Nature Biotechnology 2026（KinoPlex，Cantley/Gygi 实验室），[Zenodo DOI 10.5281/zenodo.20633591](https://doi.org/10.5281/zenodo.20633591)，CC BY 4.0

## 数据源

KinoPlex：对约 180 万个人类 S/T/Y 残基，从 2 万个 AlphaFold 结构提取约 150 个结构上下文特征，识别结构上可磷酸化位点并与 Kinase Library PSSM 相交，得到带激酶归属的高置信预测（K562 磷酸化蛋白质组学验证）。

使用文件：`Complete_KinoPlex_STY_Structural_Atlas.feather`（1.4GB，MD5 `e8962791fd728c571174e4abec8fb69a`）。已核验实际列：键 `UniProtID` + `ResidueNumber` + `Site`，附 `ResidueType`（S/T/Y）、`Motif`（15-mer）、约 150 个特征列（pLDDT、SASA、深度、二级结构距离、packing、氢键、口袋、Ramachandran、静电、氨基酸邻域、无序度等）与 `KnownSite` 标签。开放数据不含 phospho-competent 分数（其 PU 模型未开源），先验由 P2 从特征列构造。

## 与本图的适配性

本图 11,826 个位点全部为已观测磷酸化位点 → 二元"可否磷酸化"在本图池内退化。先验的信息量来自**连续结构特征的池内差异**：展示难度（暴露/埋藏/口袋开放度/无序度）与位点广度相关。

**机制定位**：KL 先验作用于固定站点的跨激酶比较；本先验是位点级常数，只改变固定激酶的跨位点排序——正是 KL 轮变差的内部指标方向（Hits@1 0.421→0.289、中位秩 482→550、加权 AP 0.328→0.304）。两者互补而非重叠。

## 计划

**P0 下载脚本**
- 新增 `data_prep/download_kinoplex.py`（Python，Range 断点续传 + MD5 校验），下载 atlas feather 至 `origin_data/kinoplex/`；该目录加 .gitignore，原始数据不进仓。脚本生成后由用户在 WSL 执行。

**P1 位点映射（物理限制）**
- EPSD 位点 → UniProt：`mapping_epsd_to_gene.csv` 反查 + `ResidueNumber` 对位 + 15-mer（中心±7）核对；多候选按位置 + 序列匹配，多行特征取均值。输出 `origin_data/kinoplex_site_map.csv`（位点节点 / UniProt / 残基位置 / 命中标记）。

**P2 先验构造**
- 复合 z-score：`SASA_Ratio`、`relative_sasa`、`disorder_score`、`AvgDepth`（取负）、`normalized_packing`（取负）标准化后平均，符号统一为"越可及越高"；未映射位点填覆盖位点的均值。输出 `origin_data/kinoplex_accessibility.npy` [11826] float32（进仓，约 47KB）。
- P1 + P2 由单脚本 `data_prep/build_struct_prior.py` 完成。

**P3 模型注入**
- `model/hgt_transformer.py`：`interaction_logits` 加 `out = out + struct_gate * struct_access[s_idx]`，`struct_gate` 标量参数 init 0（旧 checkpoint 等价）。
- `train/train_hgt_trans.py`：struct prior 加载 + `struct_gate` 进 `CALIB_PARAM_NAMES` + 校准快照 + 注入。
- 评测侧 `comparison/compare_with_ksa.py`、`comparison/score_full_data.py` 同步注入。图特征不变，无需重建图。

**P4 WSL 训练与判定（一轮，同 seed 同配置）**
- 12-08 KL 轮基线 watchlist：外部 CoPheeKSA test 层 0.912 / 去 CDK1 0.833、DARKIN macro AP 0.609；内部 Link AUC 0.906、PR-AUC 0.702、Hits@1 0.289、中位秩 550、加权 AP 0.304。
- 成功标准：内部全候选排序（Hits@1 / 中位秩 / 加权 AP）回升且外部不退；冷启动激酶与暗激酶切片单列。`struct_gate` 符号预期为正；若先验在池内无差异，gate 停在 0 = 无害空结果。

**WSL 运行顺序**

1. `python3 data_prep/download_kinoplex.py`（用户执行）
2. `python3 data_prep/build_struct_prior.py`
3. `python3 train/train_hgt_trans.py`（重训）
4. `python3 comparison/score_full_data.py`（外部对照）

## 改动记录

- 2026-12-10（P0）：新增 `data_prep/download_kinoplex.py`（断点续传 + MD5 校验，`--proxy` 可选）与 `origin_data/kinoplex/.gitignore`。
- 2026-12-10（P1+P2）：新增 `data_prep/build_struct_prior.py`（EPSD→UniProt 反查 + 残基/15-mer 核对、五特征复合 z-score、多候选取均值、未命中填均值；输出 `kinoplex_site_map.csv` + `kinoplex_accessibility.npy`）。
- 2026-12-10（P3）：`model/hgt_transformer.py` 增 `struct_gate`/`struct_access` 与 `interaction_logits` 注入；`train/train_hgt_trans.py` 增 `STRUCT_PRIOR_PATH`、`struct_gate` 进 `CALIB_PARAM_NAMES`/校准快照（日志标签 `st`）与训练前注入；`comparison/compare_with_ksa.py` 增 `load_struct_access()` 与注入（含 `compare_with_sagephos.py` 经 `cmp.main()` 自动生效）；`comparison/score_full_data.py`、`comparison/kl_dark_benchmark.py` 同步注入。
- 2026-12-10（验证）：六文件 py_compile 通过；model/train 两文件 CRLF 保真（342/342、1610/1610 行）；`build_struct_prior` 干跑（图缓存 + 合成 atlas）通过——残基过滤、15-mer 择一、多候选取均值、未命中填均值与手算期望逐值一致。
