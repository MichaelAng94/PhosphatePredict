# 结构可及性先验接入：计划与记录

- 起始：2026-12-10；最后更新：2026-12-15
- 进度：P0 下载、P1 映射、P2 先验均已完成（2026-12-15） → 下一步 P3 注入检查 + P4 重训判定
- 来源：Vanderwall et al., Nature Biotechnology 2026（KinoPlex，Cantley/Gygi 实验室），[Zenodo DOI 10.5281/zenodo.20633591](https://doi.org/10.5281/zenodo.20633591)，CC BY 4.0

## 数据源

KinoPlex：对约 180 万个人类 S/T/Y 残基，从 2 万个 AlphaFold 结构提取约 150 个结构上下文特征（论文口径；本文件实际含 193 个数值列），识别结构上可磷酸化位点并与 Kinase Library PSSM 相交，得到带激酶归属的高置信预测（K562 磷酸化蛋白质组学验证）。

使用文件：`Complete_KinoPlex_STY_Structural_Atlas.feather`（1427388946 字节 ≈ 1.43 GB，MD5 `e8962791fd728c571174e4abec8fb69a`），**已于 2026-12-11 下载完成并校验**（见下节）。

已核验实际结构（2026-12-15，`pyarrow` 24.0.0 读取）：

| 项 | 实测值 |
| --- | --- |
| 行数 | 1,757,808 |
| 列数 | 210（数值 193 / 非数值 17） |
| UniProt 数 | 20,502 |
| `KnownSite` 为真 | 106,841（占 6.08%） |
| 键 | `UniProtID`(string) + `ResidueNumber`(int32) + `Site`(如 `Q6ZQT0_9`) |

非数值列全部为元信息或类别标签：`UniProtID`、`Site`、`ResidueType`(S/T/Y)、`Motif`(15-mer)、`ChainID`、`SecondaryStructure`、`SecondaryStructureDesc`、`SeqDistToCoil`、`SpatialDistToCoil`、`Chi1/Chi2`、`phi/psi/omega`、`ramachandran_region`、`core_rim_surface`、`KnownSite`(bool)。其余 193 列为浮点/整数特征（pLDDT、SASA、深度、packing、氢键、口袋、静电、氨基酸邻域、无序度等）。

P2 依赖的五个特征列名已逐个确认存在：`SASA_Ratio`、`relative_sasa`、`disorder_score`、`AvgDepth`、`normalized_packing`；但 `AvgDepth` 本版全为 0（无信息量），实际只用四个。开放数据不含 phospho-competent 分数（其 PU 模型未开源），先验由 P2 从特征列构造。

## 与本图的适配性

本图 11,826 个位点全部为已观测磷酸化位点 → 二元"可否磷酸化"在本图池内退化。先验的信息量来自**连续结构特征的池内差异**：展示难度（暴露/埋藏/口袋开放度/无序度）与位点广度相关。

**机制定位**：KL 先验作用于固定站点的跨激酶比较；本先验是位点级常数，只改变固定激酶的跨位点排序——正是 KL 轮变差的内部指标方向（Hits@1 0.421→0.289、中位秩 482→550、加权 AP 0.328→0.304）。两者互补而非重叠。

## 下载阻断与 P0 完成（2026-12-11）

根因：本机 DNS 把 `zenodo.org` 解析成空地址（A `0.0.0.0`、AAAA `::`），Windows 与 WSL 同源，建连即 `Connection refused`，与代理、脚本无关（同期 `www.baidu.com` 200/0.12 s，出网正常；`--proxy 127.0.0.1:7890` 在 WSL 里指向 WSL 自身，宿主代理要走 `172.23.112.1:7890` 且未开）。DoH 解析正常：`188.185.40.132`、206、`Content-Length: 1427388946`。所谓"从 0.00 GB 重试"是建连就失败、`.part` 从未创建，与续传逻辑无关。

绕开：`curl --doh-url https://doh.pub/dns-query`。wget 不支持 DoH 故无解；浏览器能下但受单连接限速（实测单连接 0.78 MB/s，6 路并行 ≈4.7 MB/s）。

结果：6 段 Range 并行 302 s 下完 1,427,388,946 B，MD5 `e8962791fd728c571174e4abec8fb69a` 一致，首尾 `ARROW1`。产物 `origin_data/kinoplex/Complete_KinoPlex_STY_Structural_Atlas.feather`；留痕 `origin_data/kinoplex/download.log`。`download_kinoplex.py` 未改。

两个坑：`nohup ... &` 在 `wsl.exe -- bash -c` 会话里会被回收（日志都不生成），须让 wsl 进程常驻；PowerShell 会先解析传给 `bash -c` 的 `$`/`{}`/`()`/单引号，复杂 shell 一律写成 `.sh` 再 `bash x.sh`。

## 运行时依赖（读 atlas 必须 pyarrow）

两个解释器能力互斥，且 ABI 不同不可混用：

| 解释器 | torch_geometric | pyarrow |
| --- | --- | --- |
| `/usr/bin/python3` 3.12.3 | 有（2.x） | 无 |
| `~/miniconda3/bin/python` 3.13 | 无 | 24.0.0 |

解法（未装任何包）：用 `/usr/bin/python3 data_prep/dump_site_mers.py` 把图里的位点名与 15-mer 窗口导出成 `origin_data/kinoplex/site_mers.npz`（197 KB）；`build_struct_prior.py` 优先读该 npz，于是全流程可用 conda 解释器跑：

```bash
~/miniconda3/bin/python data_prep/build_struct_prior.py
```

产物 `kinoplex_accessibility.npy` 为 float32，训练侧 `/usr/bin/python3` 直接可读。

## P1+P2 结果（2026-12-15 跑通）

`~/miniconda3/bin/python data_prep/build_struct_prior.py`，9.6 s，峰值 2.3 GB。日志 `logs/build_struct_prior_20261215_172747.log`。

| 项 | 实测 |
| --- | --- |
| 图位点 | 11,826 |
| 命中 atlas | 8,434（71.3%），覆盖 2,467 个 UniProt |
| 未命中（填命中均值） | 3,392 |
| 多候选取均值 | 0（EPSD→UniProt、残基位置均为唯一命中） |
| 命中率 S / T / Y | 0.7091（5,151/7,264）/ 0.7280（1,849/2,540）/ 0.7092（1,434/2,022） |
| 先验分布（命中） | 均值 0.3966、标准差 0.6273、范围 [-2.086, 1.578]；1%/50%/99% = -1.351 / 0.618 / 1.310 |
| 产物 | `origin_data/kinoplex_accessibility.npy` 47,432 B（零 NaN）；`origin_data/kinoplex_site_map.csv` 11,826 行、298 KB |

**修复的 bug（静默错误，不是崩溃）**：`AvgDepth` 在本版 atlas 全为 0（唯一值 1 个），标准差 0，`(x-μ)/0` 使 `score` 整列为 NaN，旧代码会不报错地产出全 NaN 先验。已改为跳过零方差特征，实际参与合成 4 个：`SASA_Ratio`、`relative_sasa`、`disorder_score`、`normalized_packing`。

**特征相关性（atlas 全体，供后续判断权重）**：`relative_sasa` 与 `normalized_packing` −0.887、与 `disorder_score` 0.581；后两者取负号后同向叠加，故该复合分实质由"暴露度"主导，有效维度约 2。`SASA_Ratio` 与其余近乎正交（|r| ≤ 0.14）。若要改权重或降维，另起一轮并单列口径。

## 计划

> 状态（2026-12-15）：P0 已完成并通过校验，可直接从 P1 起步。

**P0 下载（已完成）**
- 产物：`origin_data/kinoplex/Complete_KinoPlex_STY_Structural_Atlas.feather`，1,427,388,946 字节，MD5 已核，`ARROW1` 首尾完整。方式见上节"P0 下载完成"。
- `data_prep/download_kinoplex.py` 未修改：其 Range 续传 + MD5 校验逻辑本身无问题，卡点在 DNS。仅在"需要重下"时才有意义，届时先做下面的预检。
- 若需重下（换机/换盘/文件损坏），两条通道仍有效。**通道 A**：DoH 取 IP → 写 hosts → 跑脚本。
  `curl -s -o /dev/null -r 0-0 -v --doh-url https://doh.pub/dns-query -L '<URL>' 2>&1 | grep 'Connected to zenodo'`
  `echo '188.185.40.132 zenodo.org' | sudo tee -a /etc/hosts`（IP 会随 CDN 变，先重取）
  **通道 B**：`curl -L --doh-url https://doh.pub/dns-query -C - -o <file>.part '<URL>'`，完成后 `mv` 去 `.part` 再 `md5sum`。
- 下载前预检（10 秒）：返回 200/206、`Content-Length` 为 `1427388946`、支持 Range；不满足即 IP 失效，回到通道 A 重取。
- 文件落 `origin_data/kinoplex/`（已加 `.gitignore`，原始数据不进仓）；`download.log` 属留痕材料，保留。

**P1 位点映射（已完成 2026-12-15）**
- EPSD 位点 → UniProt：`mapping_epsd_to_gene.csv` 反查 + `ResidueNumber` 对位 + 15-mer（中心±7）核对；多候选按位置 + 序列匹配，多行特征取均值。输出 `origin_data/kinoplex_site_map.csv`（位点节点 / UniProt / 残基位置 / 命中标记）。
- 实测命中 8,434/11,826，多候选 0，见上节。

**P2 先验构造（已完成 2026-12-15）**
- 复合 z-score：`SASA_Ratio`、`relative_sasa`、`disorder_score`、`AvgDepth`（取负）、`normalized_packing`（取负）标准化后平均，符号统一为"越可及越高"；未映射位点填覆盖位点的均值。输出 `origin_data/kinoplex_accessibility.npy` [11826] float32。
- **口径修正**：`AvgDepth` 全零、标准差为 0，已从合成中剔除（保留在代码 `FEATS` 里，运行时按零方差跳过），实际为四特征。
- P1 + P2 由单脚本 `data_prep/build_struct_prior.py` 完成。

**P3 模型注入**
- `model/hgt_transformer.py`：`interaction_logits` 加 `out = out + struct_gate * struct_access[s_idx]`，`struct_gate` 标量参数 init 0（旧 checkpoint 等价）。
- `train/train_hgt_trans.py`：struct prior 加载 + `struct_gate` 进 `CALIB_PARAM_NAMES` + 校准快照 + 注入。
- 评测侧 `comparison/compare_with_ksa.py`、`comparison/score_full_data.py` 同步注入。图特征不变，无需重建图。

**P4 WSL 训练与判定（一轮，同 seed 同配置）**
- 12-08 KL 轮基线 watchlist：外部 CoPheeKSA test 层 0.912 / 去 CDK1 0.833、DARKIN macro AP 0.609；内部 Link AUC 0.906、PR-AUC 0.702、Hits@1 0.289、中位秩 550、加权 AP 0.304。
- 成功标准：内部全候选排序（Hits@1 / 中位秩 / 加权 AP）回升且外部不退；冷启动激酶与暗激酶切片单列。`struct_gate` 符号预期为正；若先验在池内无差异，gate 停在 0 = 无害空结果。

**WSL 运行顺序**

1. ~~连通性预检~~（已完成，2026-12-11）
2. ~~下载 atlas + MD5 比对~~（已完成，2026-12-11）
3. ~~`build_struct_prior.py`~~（已完成，2026-12-15，conda 解释器）
4. `python3 train/train_hgt_trans.py`（重训）—— 下一步
5. `python3 comparison/score_full_data.py`（外部对照）

每一步执行后**立即**在下文"改动记录"追加一条：时间、确切命令、关键输出、产物路径与校验值。日志文件一律保留在 `logs/`，不覆盖、不删除。

## 留痕规则（后续工作强制遵守）

这个项目此前的排障结论反复依赖"当时到底跑了什么、输出是什么"，所以从这一轮起固定执行：

1. **命令即记录**：任何改变状态的命令（下载、构建先验、训练、评测、删改文件），执行后立刻把完整命令写进"改动记录"，不写"已处理"这类模糊描述。
2. **数值即证据**：指标、行数、耗时、校验值一律贴实测值，并注明取自哪个文件或哪段日志；推算值须标"推算"。
3. **日志不删**：`logs/` 下的训练、评测、下载日志是审计链路，重跑产生新日志而非覆盖旧日志（沿用现有的时间戳命名）。
4. **负结果也记**：走不通的通道（wget、代理、`nohup`）要留下"为什么不通"的一句话结论，避免下次重复试错。
5. **口径变更单列**：改动数据口径、阈值、评测规则时，记清"改前 → 改后 → 影响数字"，与该轮结果放在一起。
6. **本文件是该计划的唯一账本**：结构先验相关的一切进展都汇总到这里，不散落在临时笔记里。

## 改动记录

- 2026-12-10（P0）：新增 `data_prep/download_kinoplex.py`（断点续传 + MD5 校验，`--proxy` 可选）与 `origin_data/kinoplex/.gitignore`。
- 2026-12-10（P1+P2）：新增 `data_prep/build_struct_prior.py`（EPSD→UniProt 反查 + 残基/15-mer 核对、五特征复合 z-score、多候选取均值、未命中填均值；输出 `kinoplex_site_map.csv` + `kinoplex_accessibility.npy`）。
- 2026-12-10（P3）：`model/hgt_transformer.py` 增 `struct_gate`/`struct_access` 与 `interaction_logits` 注入；`train/train_hgt_trans.py` 增 `STRUCT_PRIOR_PATH`、`struct_gate` 进 `CALIB_PARAM_NAMES`/校准快照（日志标签 `st`）与训练前注入；`comparison/compare_with_ksa.py` 增 `load_struct_access()` 与注入（含 `compare_with_sagephos.py` 经 `cmp.main()` 自动生效）；`comparison/score_full_data.py`、`comparison/kl_dark_benchmark.py` 同步注入。
- 2026-12-10（验证）：六文件 py_compile 通过；model/train 两文件 CRLF 保真（342/342、1610/1610 行）；`build_struct_prior` 干跑（图缓存 + 合成 atlas）通过——残基过滤、15-mer 择一、多候选取均值、未命中填均值与手算期望逐值一致。
- 2026-12-11（P0 复盘）：下载失败定位为本机 DNS 把 `zenodo.org` 解析为空地址（A `0.0.0.0`、AAAA `::`），Windows 与 WSL 同源，非代理、非脚本；DoH 解析正常（`188.185.40.132`，206，`1427388946` B）。计划改为 hosts 钉 IP 或 curl DoH 两条通道，先预检再下载；`download_kinoplex.py` 不改。
- 2026-12-11（P0 完成）：DNS 把 `zenodo.org` 解析为空地址，改用 `curl --doh-url` + 6 段 Range 并行，302 s 下完 1,427,388,946 B，MD5 与首尾 `ARROW1` 均通过。产物 `origin_data/kinoplex/`，留痕 `download.log`。wget 不支持 DoH 故无解；`nohup &` 经 `wsl.exe -- bash -c` 会被回收。
- 2026-12-15（依赖）：`/usr/bin/python3` 有 torch_geometric 无 pyarrow，`~/miniconda3/bin/python` 反之。新增 `data_prep/dump_site_mers.py` 导出 `site_mers.npz`（11,826 位点、579 个含 `_` 的窗口），`build_struct_prior.py` 改为优先读它（`torch.load` 保留回退），全流程改用 conda 解释器。未安装任何包。
- 2026-12-15 17:25（P2 首跑，结果作废）：命中 8,434 但 npy 全 NaN——`AvgDepth` 全零、标准差 0，`(x-μ)/0` 污染整列 `score`。日志 `logs/build_struct_prior_20261215_172703.log`。
- 2026-12-15 17:27（P2 修复后重跑，有效）：加零方差跳过（并打印参与/跳过特征，实参 4 个）。9.6 s、峰值 2.3 GB；命中 8,434/11,826、2,467 个 UniProt、未命中 3,392 填均值；先验均值 0.3966、标准差 0.6273、范围 [-2.086, 1.578]、零 NaN；产物 47,432 B。日志 `logs/build_struct_prior_20261215_172747.log`。
- 2026-12-15（结构核对）：全表 1,757,808 行 × 210 列（193 数值 / 17 非数值）、20,502 个 UniProt、`KnownSite` 106,841（6.08%）；据此把"约 150 列"更正为 210 列。
- 2026-12-15（分析，未改代码）：`relative_sasa`↔`normalized_packing` −0.887、↔`disorder_score` 0.581，两个取负后同向叠加，复合分实质由暴露度主导；`SASA_Ratio` 与其余 |r| ≤ 0.14 近正交。
