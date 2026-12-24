# aging_analysis_step2_geo.py 修改计划

> 对象：`aging_analysis/geo/aging_analysis_step2_geo.py`（512 行，原 `aging_analysis_step2_geo_fixed.py`，已改名；旧版 base 与 v3 已删除，无独有代码）
> 目标：GEO 三个数据集（GSE8479 骨骼肌、GSE11882 大脑、GSE133815 肝脏）的"基因表达 ~ 年龄"Spearman 相关分析，输出 `aging_analysis/geo/data/{GSE}_age_correlation.csv`，供 `aging_comprehensive_analysis.py` 整合评分使用。
> 日期：2026-12-22；2026-12-23 更新结果目录，并新增 GEO 批量下载脚本。下载脚本已创建，未实际运行。

## 1. 问题清单

### P0：导致路径错误或结果失真

| # | 位置 | 问题 | 影响 |
|---|---|---|---|
| 1 | L34–38 | `WORK_DIR` 硬编码为已废弃的 `/mnt/d/Kinase-Diffusion`，且在模块导入时就执行 `mkdir` | 在当前仓库 `/mnt/d/PhosphatePredict` 下运行时，数据与结果写入错误目录；被 import 时产生副作用 |
| 2 | L69–77 | `from statsmodels.stats.multitest import fdrcorrection`：该函数不存在 | 永远走 `ImportError` 分支，`spearman_fdr` 列实为原始 p 值，`significant` 实际是 p<0.05，显著数被大幅高估 |
| 3 | L256、L395 | 基因符号按 `';'` 切分取首个 | GPL570（GSE11882、GSE133815）的多基因探针用 `///` 分隔，结果会产出 `ABC /// DEF` 这类"基因名"，下游按基因符号匹配时全部丢失 |
| 4 | L150–164 | GSE8479 只输出探针级结果，没有探针→基因映射 | 下游整合评分按基因符号匹配，GSE8479 的年龄相关性实际贡献为 0 |

> **勘误（2026-12-23）**：上表 #2 判断有误。`statsmodels.stats.multitest.fdrcorrection` 是真实存在的函数；`data/` 下旧结果中 `fdr > p` 的 BH 形态也证明旧运行的 FDR 确实算了。因此旧结果不需要因为"FDR 失效"而全部重跑（但因 `///` 切分和未按组织分层等原因仍建议重跑）。实现层面仍按 §2.2 统一改用 `multipletests`。

### P1：影响数据质量与可追溯性

| # | 位置 | 问题 | 影响 |
|---|---|---|---|
| 5 | L41–53、L132 | `parse_age_string` 对任何含 `age` 的字段取第一个数字，且无年龄范围校验 | 字段如 "age at diagnosis: 3" 会被当成 3 岁；无 0–120 的合理性检查 |
| 6 | L219–236 | GSE11882 的年龄信息只保留年龄，脑区等 `characteristics_ch1` 未记录 | 4 个脑区混在一起算相关，无法做事后分层或校正 |
| 7 | L441–446 | GSE133815 没有写出 `_age_info.csv`，与另两个数据集不一致 | 无法复核样本年龄解析结果 |
| 8 | L99–446 | 三个 `analyze_*` 函数约 70% 代码重复（下载、年龄解析、探针映射、基因合并、相关、FDR、写文件） | 同一类 bug 需改三处（本计划 P0 的 #2、#3 即是） |
| 9 | 无 | 日志只输出到控制台，没有文件日志 | 与 step1 不一致，无法回溯运行参数与解析统计 |

### P2：方法学与工程细节

| # | 位置 | 问题 | 说明 |
|---|---|---|---|
| 10 | L111–116 | 缓存判断的两个分支调用完全相同的 `get_GEO` | 可合并；建议加 `silence=True` 减少 GEOparse 的标准输出噪音 |
| 11 | L272–275 | 同基因多探针取均值 | 可接受；可作为可选参数改为"最大方差探针"，避免低质量探针稀释信号 |
| 12 | 全文 | `GEOparse` 在函数内导入 | 移到文件顶部，缺失时在启动阶段报清晰错误 |
| 13 | 仓库 | 原计划建议将 `aging_analysis/geo/data/`、`logs/` 加入 `.gitignore` | 两个目录均已有 Git 跟踪文件，本次不追加忽略规则 |
| 14 | 数据集 | GSE133815 仅 22 个样本 | Spearman 功效很低，FDR 后几乎不会有显著基因；建议在结果中标注样本量并在报告中说明 |

## 2. 修改方案

### 2.1 路径与副作用（对应 #1）

```python
PROJECT_ROOT = Path(__file__).resolve().parents[2]   # aging_analysis/geo/x.py → 仓库根
DATA_DIR   = PROJECT_ROOT / 'aging_analysis/geo/data'
RESULT_DIR = DATA_DIR
LOG_DIR    = PROJECT_ROOT / 'aging_analysis/geo/logs'
```

- 删除模块级的 `mkdir`，改在 `main()` 开头创建目录。
- 与 `build_joint_graph.py`、`validate_predictions.py`、step1 的 `PROJECT_ROOT` 写法保持一致。
- 相关性结果与年龄信息统一写入 `DATA_DIR`；`aging_comprehensive_analysis.py` 的 `load_geo_age_results()` 同步从 `aging_analysis/geo/data/` 读取。

### 2.2 FDR 校正（对应 #2）

- 改用 `statsmodels.stats.multitest.multipletests(pvals, method='fdr_bh')[1]`。
- 若 `statsmodels` 不可用：`spearman_fdr` 置为 `NaN`、`significant` 置为 `False`，并输出一次 WARNING。**不得**再用原始 p 值冒充 FDR。
- 修复后在日志中同时输出 `p<0.05` 与 `FDR<0.05` 的数量，便于与旧结果对比。

### 2.3 探针→基因映射（对应 #3、#4、#8）

- 抽出公共函数 `build_probe_to_gene(gpl) -> dict`：
  - 兼容 `'ID'`/`'ID_REF'` 与 `'Gene Symbol'`/`'Gene symbol'` 列名；
  - 基因符号按 `re.split(r'\s*(?:///|;|---)\s*', sym)` 切分，取第一个非空项并 `strip()`。
- 抽出 `collapse_to_genes(expr_df, probe_to_gene) -> DataFrame`，替换 L261–275、L400–414 的重复实现。
- GSE8479 补充同样的映射，输出两份文件：
  - `GSE8479_age_correlation.csv`：**基因级**（与另两个数据集口径一致，供下游使用）；
  - `GSE8479_age_correlation_probe_level.csv`：探针级（保留现有信息）。
- 需在 WSL 上确认 GPL2700（Agilent）注释表的列名与多基因分隔符，再最终确定切分规则。

### 2.4 年龄解析加固（对应 #5、#6、#7）

- `parse_age_string` 改为正则 `age[^0-9]{0,15}(\d{1,2})\b`，并校验 `0 <= age <= 120`，否则返回 `NaN`。
- 每个数据集在解析后输出：有效样本数、年龄范围、**未能解析样本的原始元数据**（最多打印 5 条），用于人工核对。
- `_age_info.csv` 统一为三个数据集都写出，列：`sample, age, title, characteristics`（`characteristics` 用 `;` 连接）。GSE11882 额外解析 `brain region` 字段单独成列，便于后续分层分析。

### 2.5 结构重构（对应 #8）

- 用数据集配置表驱动，三个 `analyze_*` 合并为一个 `analyze_dataset(gse_id, cfg)`：

```python
DATASETS = {
    'GSE8479':   {'tissue': 'skeletal muscle', 'age_from': 'characteristics', 'level': 'both'},
    'GSE11882':  {'tissue': 'brain',           'age_from': 'title',          'level': 'gene'},
    'GSE133815': {'tissue': 'liver',           'age_from': 'title_then_characteristics', 'level': 'gene'},
}
```

- 流程固定为：下载/缓存 → 解析年龄 → 映射探针 → 合并基因 → Spearman → FDR → 写结果 → 写年龄信息。
- `main()` 的 `--dataset`、`--list` 行为保持不变，`--list` 输出从配置表生成。

### 2.6 日志与依赖（对应 #9、#10、#12）

- 仿照 step1：`main()` 中同时配置控制台与文件 handler，文件名 `logs/geo_step2_{时间戳}.log`。
- `GEOparse`、`scipy.stats.spearmanr`、`statsmodels` 移到文件顶部导入；启动时打印各依赖版本。
- `get_GEO(..., silence=True)`，缓存判断合并为一行调用。

### 2.7 仓库配置（对应 #13）

- `aging_analysis/geo/data/` 和 `aging_analysis/geo/logs/` 均已有 Git 跟踪文件，本次不修改 `.gitignore`。

## 3. 实施顺序

1. 路径与副作用（#1）→ 先保证在当前仓库能正确落盘。
2. FDR 修复（#2）→ 这是结果正确性的底线。
3. 探针映射与 GSE8479 基因级输出（#3、#4）→ 决定下游能否使用。
4. 年龄解析加固与 age_info 统一（#5–#7）。
5. 结构重构（#8）→ 在以上行为固定后再做，重构前后输出必须逐行一致。
6. 日志、依赖、`.gitignore`（#9–#13）。

## 4. 验证清单

| 项目 | 通过标准 |
|---|---|
| 路径 | 从仓库根目录以外的位置运行，数据、年龄信息与相关性结果仍统一落在 `aging_analysis/geo/data/`，日志落在 `aging_analysis/geo/logs/` |
| FDR | 日志显示使用 `multipletests`；`spearman_fdr >= spearman_p` 对所有行成立；临时卸载 statsmodels 时 `significant` 全为 False |
| 探针映射 | 输出基因名中不包含 `///` 或 `;`；GSE11882 映射探针数与 GPL570 中有基因符号的探针数一致 |
| GSE8479 | 同时产出基因级与探针级两个文件，基因级行数 < 探针级行数 |
| 年龄解析 | 三个数据集的有效样本数不低于修复前（GSE8479 应为 65、GSE11882 应为 173、GSE133815 应为 22）；解析出的年龄全部在 0–120 |
| 重构一致性 | 重构前后三个 `_age_correlation.csv` 的 `spearman_r` 列逐行相等（允许行序不同） |
| 下游衔接 | `aging_comprehensive_analysis.py` 的 `load_geo_age_results()` 能直接读取三个新结果文件 |

## 5. 需要确认的事项

1. **GPL2700 的注释格式**：GSE8479 补基因级输出依赖 Agilent 平台表的列名和多基因分隔符，需要在 WSL 上查看 `gpl.table.columns` 后定稿。
2. **是否重构**：合并三个 `analyze_*` 函数会改动约 250 行。若希望改动最小，可只做 #1–#7、#9–#13，把重复代码留到下一轮。
3. **GSE133815 是否保留**：22 个样本的 相关分析功效很低。保留则需在报告中注明；不保留可减少约 80 行代码。
4. **旧结果处理**：`results/` 中已有的 `*_age_correlation.csv` 是 FDR 失效版本产出的，修复后需要重新运行三个数据集再供综合分析使用。

## 6. 更多 GEO 数据下载脚本（2026-12-23，已实现）

### 6.1 目标与边界

- 已新增独立脚本：`aging_analysis/geo/download_geo_datasets.py`。
- 用于按 GSE ID 批量下载并缓存更多 GEO 数据集，统一写入 `aging_analysis/geo/data/`。
- 下载与分析解耦：新下载的数据集**不会自动加入** `aging_analysis_step2_geo.py` 的 `DATASETS`，也不会自动执行 Spearman 分析。
- 本计划不自动安装依赖、不删除已有缓存、不覆盖已有分析结果。

### 6.2 数据集指定方式

脚本支持两种输入方式，可单独或组合使用：

1. 命令行传入一个或多个 `--gse GSE编号`；
2. 通过 `--ids-file` 读取文本清单，每行一个 GSE ID，允许空行和 `#` 注释。

- 使用 `GSE\d+` 校验编号，非法编号直接记录并跳过。
- 后续可在脚本内置候选数据集配置表，记录 `gse_id`、`tissue`、`platform`、`age_from` 和备注，但候选清单需要另行筛选后再加入。
- 新增数据集优先满足：人类表达谱、具有可解析年龄、具有探针到基因注释、组织方向与项目一致、样本量足够且不与现有队列重复。

### 6.3 下载与缓存流程

1. 启动时创建 `data/` 和 `logs/`，记录运行参数及依赖版本。
2. 逐个检查本地缓存；已存在且可读取时直接复用，不重复下载。
3. 对未缓存数据集调用 `GEOparse.get_GEO(..., destdir=DATA_DIR, silence=True)`。
4. 下载后记录样本数、平台数、探针数和实际缓存位置，确认对象可读取。
5. 单个数据集失败时记录异常并继续后续 ID，最后汇总成功、缓存命中和失败数量。
6. 不自动安装 GEOparse；缺少必需依赖时写入清晰错误日志并退出。

### 6.4 日志与下载清单

- 本地日志：`aging_analysis/geo/logs/geo_download_{时间戳}.log`。
- 下载清单：`aging_analysis/geo/data/geo_download_manifest.csv`。
- 清单字段：
  - `gse_id`
  - `status`（downloaded / cached / invalid / failed）
  - `cache_path`
  - `n_samples`
  - `n_platforms`
  - `n_probes`
  - `message`
  - `checked_at`
- 清单用于追溯下载结果，不作为年龄解析或分析有效性的证明。

### 6.5 命令行行为

```text
python aging_analysis/geo/download_geo_datasets.py --gse GSE编号 --gse GSE编号
python aging_analysis/geo/download_geo_datasets.py --ids-file geo_ids.txt
```

- 不提供默认批量下载清单，避免未确认的数据集被自动下载。
- 下载失败时保留错误信息；网络重试、超时和并发设置保持简单，首版不做并发下载。

### 6.6 后续验证

- 已缓存 ID 不重复下载，状态记录为 `cached`。
- 新增一个小型 GSE 能下载并写入正确目录与清单。
- 非法 ID、网络失败和缺失依赖均有明确日志，且不阻断其他合法 ID。
- 脚本只产生下载数据、清单和日志，不生成或覆盖任何 `_age_correlation.csv`。
- 若需要将新数据集纳入年龄分析，再单独补充其年龄来源、平台映射和组织配置，并加入 step2 的 `DATASETS` 后验证。

### 6.7 完成记录

- 已实现命令行与文件输入、编号校验、去重、缓存直读、顺序下载、失败继续和控制台/文件日志。
- 缓存分支通过 `filepath` 直接读取本地 SOFT 或 series matrix 文件，不重复联网；无缓存时才按 GSE ID 下载。
- 清单逐条更新并保留其他历史记录；GPL 注释未加载时探针数留空并在 `message` 中说明。
- 未设置默认下载清单，未修改 step2 的 `DATASETS`，未生成或覆盖 `_age_correlation.csv`。
- `data/` 与 `logs/` 已有 Git 跟踪文件，`.gitignore` 未修改。
- 已通过 `py_compile` 语法检查；未运行下载，6.6 的缓存、网络和依赖行为仍待在 WSL 实测。

### 6.8 候选数据集筛选记录（2026-12-23）

仅核查 GEO 网页元数据，**未下载表达矩阵、注释或原始文件，未修改代码**。

| 优先级 | 数据集 | 组织与设计 | 平台 | 适配判断 |
|---|---|---|---|---|
| 1 | [GSE25941](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE25941) | 人股外侧肌，36 例健康人；年轻 15 例（25±1 岁）、老年 21 例（78±1 岁） | GPL570 | **首选肌肉队列**。年龄、性别字段规范；现有下载流程及 GPL570 注释支持可复用 |
| 2 | [GSE61260](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE61260) | 人肝脏，134 例，10–85 岁；含年龄、性别、BMI、疾病状态 | GPL11532 | **首选肝脏队列**。样本量和连续年龄有优势；需校正 BMI，或优先分析 `diseasestatus: Normal Control` 子集 |
| 3 | [GSE69832](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE69832) | 健康人外周血白细胞，43 例，14–93 岁 | GPL6244 | **补充血液队列**。健康设计和年龄跨度较好，年龄位于 `characteristics_ch1`；样本量偏小 |
| 备选 | [GSE33000](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE33000) | 人 DLPFC，624 例；非痴呆对照、AD、HD 混合 | GPL4372 | 样本量大，但须筛除非痴呆对照；年龄在 `characteristics_ch2`，现有年龄解析只读 `ch1`，且为双色芯片，需额外适配后再下载 |

首轮初筛顺序为 `GSE25941 → GSE61260 → GSE69832`；扩展复核后的最新优先级见 **6.9**。

**首轮暂不推荐：**
- **GSE48350**：正常对照与现有 GSE11882 来源重叠，且混入 AD，新增独立验证价值有限。
- **GSE9103**：包含运动训练前后样本，健康人与疾病组不匹配，年龄分析需复杂分层。
- **GSE24335**：主要适合肥胖、糖尿病和 NASH 代谢分析，不宜作为优先衰老队列。

### 6.9 扩展备选池（42 个数据集，2026-12-23）

以下编号均已通过对应 GEO Series 页面核对；聚合检索结果与 Series 页面不一致时，以 Series 页面为准。样本记录数不一定等于独立个体数，单细胞、重复采样、多脑区和多平台数据已特别标注。**本节仅记录候选，不代表开始下载。**

#### A. 优先及常规备选（24 个）

| 数据集 | 组织/设计与规模 | 平台/类型 | 使用建议与限制 |
|---|---|---|---|
| [GSE5086](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE5086) | 股外侧肌，81 人，20–84 岁 | GPL570 | **肌肉首选**；连续年龄、样本量较好，现有注释流程可复用 |
| [GSE164471](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164471) | 健康人骨骼肌，53 个 RNA-seq 样本 | GPL16791 | **肌肉首选**；BLSA/GESTALT，附 ENSG counts 和转录本 TPM，适合独立技术验证 |
| [GSE58137](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE58137) | 血液，359 个样本记录，12–107 岁 | GPL10558、GPL6947 | **血液首选**；年龄跨度大，须按平台分批，部分临床变量受数据使用限制 |
| [GSE18876](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE18876) | 健康男性皮肤，98 人，27–87 岁 | GPL5175 | **皮肤首选**；健康、年龄设计清晰，但仅男性 |
| [GSE61260](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE61260) | 肝脏，134 人，10–85 岁 | GPL11532 | **肝脏首选**；含年龄、性别、BMI、疾病状态，需校正 BMI 或筛选正常对照 |
| [GSE193141](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE193141) | PBMC，159 个样本记录；主分析 157 人，20–74 岁 | RNA-seq | **血液高优先**；健康供体、附基因 counts，注意种族/细胞组成和男女比例 |
| [GSE65219](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE65219) | PBMC，176 人；96 名 ≥92 岁老人、80 名年轻人 | GPL15988 | 适合极端年龄和性别分层，但不是连续全生命周期 |
| [GSE73089](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE73089) | PBMC，120 个样本记录，50–90 岁 | GPL4133 | 中老年人免疫衰老；年轻年龄范围缺失，含 patients/controls 描述，需核查状态 |
| [GSE74752](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE74752) | PBMC，90 个样本记录，50–90 岁 | GPL4133 | 与 GSE73089 同研究不同子系列；不要混合后当作独立重复 |
| [GSE71620](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE71620) | 前额叶，420 个样本记录；设计分析 146 人、BA11/BA47 | GPL11532 | 高价值脑队列；需 QC、按个体去重，并校正昼夜节律/死亡时间 |
| [GSE96749](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96749) | 左心房，73 人 | GPL23191 | 心脏组织，年龄与肾病同时研究；需校正肾功能 |
| [GSE96750](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE96750) | 左心室，57 人 | GPL23191 | 与 GSE96749 同研究、不同组织；肾功能是重要混杂因素 |
| [GSE107037](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE107037) | 肝脏，33 人 | GPL570 | 表达子系列；规模较小但设计直接，勿误用同项目的甲基化子系列 |
| [GSE25941](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE25941) | 股外侧肌，36 名健康人；15 年轻、21 老年 | GPL570 | 易接入现有流程；二组年龄设计，样本量中等 |
| [GSE47881](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE47881) | 骨骼肌，89 个样本记录、44 人，18–75 岁 | GPL570 | 仅取训练前基线，避免训练效应和重复个体 |
| [GSE8479](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE8479) | 骨骼肌，65 个样本记录、26 人，20–75 岁 | GPL2700 | 仅用 exercise 前基线；旧平台需探针映射 |
| [GSE69832](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE69832) | 健康人外周血白细胞，43 人，14–93 岁 | GPL6244 | 健康设计和年龄跨度好，样本量偏小 |
| [GSE141255](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE141255) | 结肠和十二指肠隐窝，22 个表达样本 | GPL10904 | 补充肠道组织；需按部位分层，不要误用同项目的甲基化子系列 |
| [GSE182338](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE182338) | 乳腺上皮，120 个样本记录；46 名女性，20–69 岁 | RNA-seq | 新组织且细胞类型明确；需处理细胞类型、BMI 和乳腺癌风险分层 |
| [GSE136344](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE136344) | 股外侧肌，30 名男性 | GPL5175 | 年轻、健康老年和代谢综合征老年；优先年轻与健康老年比较 |
| [GSE38718](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE38718) | 肱二头肌，22 人；男女各 7 年轻、4 老年 | GPL570 | 适合性别分层，但每组很小 |
| [GSE1428](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE1428) | 股外侧肌，22 名男性；10 年轻、12 老年 | GPL96 | 经典小型肌肉队列，旧平台 |
| [GSE674](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE674) | 骨骼肌，12 人，20–85 岁 | GPL96 | 连续年龄但样本很小，仅作补充 |
| [GSE28422](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE28422) | 股外侧肌，110 个样本记录、28 人 | GPL570 | 每人 4 次活检；只用首次训练前基线，不能把 110 个样本当独立个体 |

#### B. 条件性、疾病或特殊设计队列（12 个）

| 数据集 | 组织/设计与规模 | 平台/类型 | 主要限制 |
|---|---|---|---|
| [GSE33000](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE33000) | DLPFC，624 个样本记录 | GPL4372 | 非痴呆、AD、HD 混合；年龄在 `characteristics_ch2`，双色芯片，需扩展解析 |
| [GSE15745](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE15745) | 小脑和前额叶，320 个跨平台样本记录 | GPL6104、GPL6106 | 含 miRNA 与表达数据；需按平台/组织拆分并核对年龄字段 |
| [GSE104687](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE104687) | 前额叶，376 个样本记录、107 个脑 | RNA-seq | 主要为 50 岁以上人群，含 TBI；用对照并处理同一个体重复 |
| [GSE94496](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE94496) | 单核细胞，208 个样本记录、22 人，19–63 岁 | GPL10558 | 未刺激及多种 LPS 条件混合；仅用 baseline 或重复测量模型 |
| [GSE227812](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE227812) | 血液，221 个样本记录、57 人，18–86 岁 | RNA-seq | 应激前后重复采血；仅用基线，另含 ELA 和药物敏感性因素 |
| [GSE343072](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE343072) | 骨骼肌，69 个 CAGE-Seq 样本 | CAGE-seq | 健康年轻、老年及 4 类疾病组；CAGE 计数和疾病分层需专门处理 |
| [GSE20142](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE20142) | 全血白细胞，1240 个样本记录，16–70 岁 | GPL6480 | 乳糜泻及变异型队列；可做敏感性分析，须校正疾病/炎症状态 |
| [GSE24335](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE24335) | 肝脏，40 人 | GPL6244 | 肥胖、糖尿病、NASH 混杂，不是纯衰老队列 |
| [GSE9103](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE9103) | 股外侧肌，40 个样本记录 | GPL570 | 运动训练前后重复测量，健康人与疾病组不匹配 |
| [GSE48350](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE48350) | 4 个脑区，253 个样本记录 | GPL570 | AD 混合；正常对照与现有 GSE11882 来源重叠 |
| [GSE282079](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE282079) | 小脑分选细胞类型，318 个样本记录 | RNA-seq | 含 AD、ALS、FTD、CBD、PD；按细胞类型和疾病过滤，供体数不等于记录数 |
| [GSE50811](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE50811) | HUVEC，6 个培养样本 | GPL4133 | 复制衰老与热应激衰老；仅作体外机制参照，不用于供体年龄分析 |

#### C. 单细胞、体外或极小样本补充（6 个）

| 数据集 | 设计与规模 | 平台/类型 | 定位 |
|---|---|---|---|
| [GSE81547](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE81547) | 人胰腺，2544 个单细胞 | Smart-seq2 | 供体跨多个年龄段；细胞数不是独立样本数，需伪批量/供体模型 |
| [GSE104379](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE104379) | 骨髓 HSC 富集群，650 个细胞、9 名供体 | scRNA-seq | 5 年轻、4 老年；仅适合供体层面或伪批量验证 |
| [GSE45287](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE45287) | 内皮细胞、成纤维细胞等，45 个样本记录 | GPL6244 | 年轻人来源细胞与体外复制衰老混合，不等同供体年龄 |
| [GSE35570](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE35570) | 老年人冠状动脉内皮细胞，10 个培养样本 | GPL10558 | 不同培养代数，不能用于正常人体年龄连续分析 |
| [GSE33811](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE33811) | 内皮细胞，24 个培养样本 | GPL10558 | 青年细胞衰老及老年供体细胞，低/高血清与培养代数混杂 |
| [GSE56036](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE56036) | 成纤维细胞复制或应激衰老，19 个培养样本 | GPL6480 | 仅作细胞衰老机制参照，**不用于供体 chronological age 验证** |

**最新建议：** 第一批优先评估 `GSE5086、GSE164471、GSE58137、GSE18876、GSE61260`；第二批从 `GSE193141、GSE65219、GSE71620、GSE96749、GSE107037` 中按组织覆盖选择。RNA-seq、单细胞、双色芯片和重复测量数据不能直接套用现有芯片流程，下载前先单独写解析与 QC 方案。

### 6.10 下载执行记录（2026-12-23 11:57–12:03）

按 6.9 优先级执行 `download_geo_datasets.py --ids-file aging_analysis/geo/geo_priority_ids.txt`，**21 个数据集全部成功，failed=0**，耗时约 6 分钟，缓存共 778 MB。

- 清单：`aging_analysis/geo/data/geo_download_manifest.csv`；日志：`aging_analysis/geo/logs/geo_download_20261223_115706.log`。
- 单平台探针数：GPL570 类 54675、GPL11532 类 33297、GPL6244 类 33297、GPL23191 类 19807、GPL10558 类 47322、GPL5175 类 316919、GPL96 类 22283。
- 多平台：`GSE58137`（2 平台）、`GSE674`（2 平台），下游需按平台分批。
- **RNA-seq 三个数据集仅取到元数据**：`GSE164471`（5.9 KB）、`GSE193141`（8.9 KB）、`GSE182338`（16 KB）的 family soft 不含表达值，探针数记录为 0，实际分析需另下补充 counts 文件（如 GSE164471 的 `GESTALT_Muscle_ENSG_counts`）。
- 已存在缓存未重复下载：`GSE8479、GSE11882、GSE133815`。
- 待办：RNA-seq 补充文件下载、双色芯片（GSE33000/GSE674）与重复测量数据的解析方案。

**补充文件补齐（12:24）：** 4 个 counts/TPM 文件全部下载并通过 gzip 完整性校验，记录见 `aging_analysis/geo/data/geo_suppl_download.csv`，文件存于 `data/<GSE>_suppl/`。

| 数据集 | 文件 | 大小 | 维度 | 年龄字段 |
|---|---|---|---|---|
| GSE164471 | `GESTALT_Muscle_ENSG_counts_annotated.csv.gz` | 5.4 MB | 53 样本 + 10 注释列 | `age` 53/53；列名含 `MUSCLE_AGE##` |
| GSE164471 | `GESTALT_Muscle_ENST_TPM_annotated.csv.gz` | 40.0 MB | 53 样本（与 counts 完全同名）+ 24 注释列 | 同上 |
| GSE193141 | `rna_counts_011622.csv.gz` | 7.0 MB | `Geneid,GeneSymbol` + 159 样本 | `age` 159/159 |
| GSE182338 | `LEP_MEP_raw_counts_matrix.csv.gz` | 4.0 MB | 120 样本（首列空表头） | `age` 120/120，16–72 岁 |

- 各数据集 `GSE*_RAW.tar` 未下载（GSE164471 为 14 GB 原始测序文件，无必要）。
- **GSE182338 实为 48 名供体、120 个样本**：LEP 61 + MEP 59，同一供体多细胞类型，必须按供体聚合或分层，不能把 120 当独立样本。
- 年龄字段在三个数据集中均 100% 完整，无缺失。

## 7. 多数据集版实施记录（2026-12-23，已改代码，未运行分析）

针对 `geo_priority_ids.txt` 的 21 个数据集重写 `aging_analysis/geo/aging_analysis_step2_geo.py`（不再是旧 3 数据集的硬编码流程）：

- **路径**：`PROJECT_ROOT` 派生，只读本地缓存（不联网下载）；结果与年龄信息统一写入 `data/`；日志写 `logs/geo_step2_*.log`；汇总写 `data/geo_step2_manifest.csv`（单数据集失败不阻断后续，但若有 failed/missing_data 退出码为 1）。
- **数据集入口**：默认读 `geo_priority_ids.txt`，也支持 `--gse`（可重复）和 `--ids-file`；`--list` 列出各数据集走的通道（soft / suppl）。
- **两条表达通道**：
  - `soft`：GEOparse 读 family soft（或 series_matrix 回退），跨平台合并探针→符号映射（兼容 `Gene Symbol`/`Gene symbol`/`SYMBOL` 等列名，按 `///`、`|`、`;` 切分），合并到基因级。
  - `suppl`：针对 SOFT 无表达值的三个 RNA-seq 系列，读取已下载的补充文件并按 GSM 关联、CPM+log2 标准化：
    - `GSE164471`：`ENSG_counts_annotated` 文件，符号取 `HG19en82 Gene Name` 列，列名去 `_COUNT` 后按 title 关联；
    - `GSE193141`：符号取 `GeneSymbol`，列名（`RNA_CR_xxx`）与 title 直接关联；
    - `GSE182338`：用 `(strain_id, LEP/MEP)` 复合键关联（同键多 GSM 时不强行配对），ENSG→symbol 走 mygene 在线查询并缓存到 `data/ensg_to_symbol_map.csv`，失败时保留 ENSG ID 并在 manifest 标记 `gene_mapped=False`。
- **年龄解析**：支持小数年龄（`age: 45.12`）、`Age(yrs.): 34`、`age (y): 19.7` 等格式，范围校验 0–120；数值缺失时尝试 title（`91yrs`/`Age_71`）；纯分类标签（如 Young/Old）若恰好两档且方向明确则编码为 0/1 并记录到 manifest 的 `binary_age`（GSE25941、GSE38718、GSE28422 属于这种情况），无法判断的标签只记入 `age_label` 不猜。`age group` 字段跳过不当作数值。
- **分层与基线过滤**：按 `tissue`（必要时加 `region`/`cell type`/LEP·MEP）分组算 Spearman，组内 BH-FDR（`multipletests`；statsmodels 不可用时按 §2.2 置 NaN 且 `significant=False`）。GSE47881、GSE28422 按标题只保留训练前基线样本。GSE182338 会按 LEP/MEP 分组，避免同供体两类细胞混算。每组最少 10 个样本。
- **GSE8479**：不在优先级清单里（旧结果已在 `data/`），如需重跑用 `--gse GSE8479`，会额外输出 `_age_correlation_probe_level.csv`。GSE11882 只有 series matrix（无 GPL 注释），直接重跑会退化为探针级，不建议覆盖现有基因级结果。
- **旧结果说明**：`data/` 下已有的 `GSE8479/GSE11882/GSE133815` 三个 `_age_correlation.csv` 的 FDR 是真实计算的，但它们用的是旧版 age_info 格式且未按脑区/组织分层，如需统一格式可单独重跑。
- **验证情况**：已通过 `py_compile`；向量化 Spearman 与 `scipy.stats.spearmanr` 在随机数据上 r、p 一致；年龄解析、pre/post 过滤、二分类年龄编码均做了纯函数自检。未在 WSL 上运行真实 GEO 分析。
- **待 WSL 运行确认**：
  1. `GSE65219` 的 family soft 未同步到本机 `data/`，在 WSL 上运行时若不存在会记为 `missing_data`。
  2. 本机样本中 `GSE1428`（前几个 GSM 的 characteristics 未显示年龄）与 `GSE674`（双平台，`C1-U133B` 等标题）的年龄字段是否能全部解析，需看运行日志与 `_age_info.csv`。
  3. GSE11882 的 `gene_symbol` 列、GSE8479（GPL2700）的列名是否被 `GENE_SYMBOL_COLUMNS` 覆盖，若日志报"未找到 ID/Gene Symbol 列"需补列名。
  4. `aging_comprehensive_analysis.py` 尚未适配（仍用旧预测列名、`load_geo_age_results` 默认读 `aging_analysis/geo/results` 而非 `data`、`build_platform_map` 未调用）；本版 step2 输出的 `tissue` 列在旧 `load_geo_age_results` 中会被忽略（只保留 gene/correlation/p/fdr 并覆盖同名分组行），多组织数据集的多个分组会在整合时互相覆盖，后续接 comprehensive 前需先处理这一点。

### 6.11 首次运行诊断（2026-12-24）

- 原日志 `geo_step2_20261224_104010.log`：21/21 均在元数据解析处失败，原因是 GEOparse `GSM` 无 `.gsm` 属性。
- **已修 1 行**：`gsm.gsm` → `gsm.name`。
- 单跑 GSE5086 已通过：81 样本、22880 基因，FDR<0.05 为 239；日志 `geo_step2_20261224_104344.log`。
- 尚未改的大问题：GSE58137/GSE674 需按平台拆分；GSE182338 需处理同供体多细胞类型；RNA-seq 应补充过滤与标准化验证；接入 comprehensive 前需保留 tissue 分组，避免覆盖。

### 6.12 多平台拆分与年龄/join 修复（2026-12-24，已改代码，已本地验证，待 WSL 重跑）

代码改动（`aging_analysis_step2_geo.py`）：

1. `parse_sample_meta` 新增 `platform` 字段；数值年龄兜底链改为 characteristics → `source_name_ch1` → title（GSE674 的年龄在 source_name 的 "NN yr old"）；数值全缺失时从 source_name/description/title 识别 young/old 标签记入 `age_label`（GSE1428 的年龄是 description 里的 Young/Older 标签），走既有二值编码。`_age_info.csv` 相应多出 `platform` 列。
2. `expr_from_soft` 按 GSM 平台拆分：每平台用自身探针集切片 pivot 矩阵、自身 GPL 做映射（`build_probe_symbol_map` 新增 `gpl_id` 限定，不再跨平台混并），返回 `{平台: 矩阵}`；多平台系列各平台独立分析，组名带平台后缀（如 `whole_series|GPL96`），FDR 按平台分组。单平台系列的组名与行为不变（GSE5086 已有结果可对齐）。
3. `expr_from_suppl`：
   - GSE182338 供体级聚合：菌株段取 `parts[1]`（`25xxx_RNA_` 批次取 `parts[2]`），覆盖 `14882_71C_MEP_..` / `25391_RNA_C002R_MEP_..` / `33686_112R_org_MEP_..` / `27005_112R_MEP_..` 四类列名；同键多列（rep）均值合并到代表 GSM，即每个 供体×细胞类型 一个观察。
   - RNA-seq 低表达过滤：CPM≥1 于过半样本的基因保留后再 log2；合并同 GSM 多列改为转置写法（`groupby(axis=1)` 已废弃）。
4. `process_gene_age` 增 `group_tag` 参数；`process_dataset` 按平台循环调用，各数据集输出仍为单文件、`tissue` 列区分平台。

本地验证（Mac，无 GEOparse）：
- `py_compile` 通过；合成数据干跑 15 项断言全过：年龄解析四种风格、二值编码、双平台拆分端到端（r=±1、组名/FDR 分组正确）、suppl 供体级 join + CPM 过滤的数值逐一对上手算期望。
- 真实元数据扫描：GSE58137 359/359 数值年龄（15.9–77.8；GPL6947:253 + GPL10558:106）；GSE674 30/30（20–71；GPL96/GPL97 各 15）；GSE1428 22 标签（young 10 / old 12）→ 二值编码；GSE182338 120/120 数值年龄（16–72），join 后 95 个 供体×细胞类型 列（MEP 47 / LEP 48，48 供体），CPM 过滤后 12061 行，NaN 0%。§7 待确认第 2 条（GSE1428/GSE674 年龄字段）已解决。

待 WSL 重跑：`python aging_analysis/geo/aging_analysis_step2_geo.py`（全清单，命令同前）；GSE5086 重跑结果应与 `104344` 日志一致。
