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
