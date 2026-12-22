# aging_analysis_step1_gtex.py 修正计划

> 目标文件:`aging_analysis/aging_analysis_step1_gtex.py`(v6 - 本地文件)
> 参照代码:`prediction/predict_kinase_substrate.py`、`prediction/validate_predictions.py`、`graph/build_joint_graph.py`、`data_prep/kinase_names.py`
> 本阶段只出计划,不改代码。

## 1. 现状与实测数据盘点

先确认脚本"假设存在"的数据与仓库"实际存在"的数据,这是所有问题的根源。

| 脚本引用的路径 | 实际状态 | 仓库中的真实对应物 |
|---|---|---|
| `predictions/kinase_substrate_predictions.csv`(第 620 行 `PREDICTIONS_FILE`) | ❌ 目录名错(复数 `predictions`) | `prediction/kinase_substrate_predictions.csv`(单数) |
| `mapping_ensp_to_epsd.csv`(第 621 行,根目录) | ❌ 根目录无此文件 | `origin_data/mapping_ensp_to_epsd.csv` |
| `model_kinase_list.txt`(第 622 行) | ❌ 全仓库不存在 | 无直接替代,见 §4.3 |
| `aging_analysis/gtex/data/full_substrate_mapping.csv`(第 445 行默认) | ❌ 不存在 | 需自建或改用现有映射,见 §4.2 |
| `gtex_tissue_list.json`(第 58 行) | ❌ 不存在 | 仅 API 分支用到,本地分支不需要 |
| `expression_matrices/GTEx_Analysis_v11_eQTL_expression_matrices`(第 297、700 行) | ❌ 目录不存在 | 需用户提供 GTEx v11 bed.gz |

**预测文件真实表头**(`prediction/kinase_substrate_predictions.csv`,实测):

```
kinase,site,probability
AAK1,EP0000009_S135,0.1627105474472046
```

- 列名全小写:`kinase` / `site` / `probability`。
- `site` 格式 = `{EPSD}_{AA}{Position}`,与 `build_joint_graph.py:208` 生成的 `site_id` 一致。
- 另有 `prediction/kinase_substrate_high_conf.csv`(高置信子集,3527 个唯一 EPSD),更适合作为默认输入。

**可用映射文件实测覆盖率:**

- `origin_data/mapping_epsd_to_gene.csv` → 列 `epsd_id, uniprot_id, gene_symbol`,2532 个唯一 EPSD。与 high_conf 的 3527 个 EPSD 交集 2242(约 64%)。
- `origin_data/mapping_ensp_to_epsd.csv` → 列 `ensp_id, uniprot_id, position, epsd_id`,仅 1401 行有非空 `epsd_id`,覆盖偏低。
- `origin_data/kinase_substrate_pairs_detailed.csv` → 列 `EPSD_ID, UniProt, Position, Kinase, Source`,含 UniProt,可作 EPSD→UniProt 的补充来源。

## 2. 阻塞级 Bug(P0,不改就跑不起来 / 结果错误)

### 2.1 预测文件列名全部对不上(第 267–276 行)
`build_ks_pairs_from_predictions` 使用:
- `df.sort_values('Probability')` → 实际列是 `probability`
- `row['Kinase']` → 实际是 `kinase`
- `row['Substrate_site']` → 实际是 `site`

`load_predictions()` 在 `validate_predictions.py:119` 的规范写法是用正则解析:
```python
df['site'].astype(str).str.extract(r'^(EP\d+)_([STY])(\d+)$')
```
**修正:** 统一改用真实列名;`site` 解析复用 `validate_predictions.py` 的正则(顺带校验 AA∈{S,T,Y}、拿到 Position),而非现在的 `re.match(r'(EP\d+)_', ...)`。

### 2.2 PREDICTIONS_FILE 目录名错误(第 620 行)
`'predictions/...'`(复数)不存在,函数默认值(`第 257 行`)却是 `'prediction/...'`(单数),二者自相矛盾,`main()` 传入的是错误的那个。
**修正:** 与 §3 一起改成基于 `BASE_DIR` 的绝对路径,并统一为单数 `prediction/`;默认建议指向 `kinase_substrate_high_conf.csv`。

### 2.3 全仓库路径都是相对 CWD,而非相对脚本
脚本内所有路径都假设"从项目根目录运行";而 `build_joint_graph.py:29` 和 `validate_predictions.py:19-23` 的仓库规范是:
```python
BASE_DIR = os.path.dirname(os.path.abspath(__file__))          # 或 Path(__file__).resolve().parents[1]
MAPPING  = os.path.join(os.path.dirname(BASE_DIR), 'origin_data', '...')
```
本脚本位于 `aging_analysis/`,需以 `parents[1]` 定位项目根。
**修正(第 618–622 行、第 58、170、194、219、257、297、445、618–622、648–653、700 行等所有默认路径):** 引入 `PROJECT_ROOT = Path(__file__).resolve().parents[1]`,所有输入用 `PROJECT_ROOT / ...`,输出目录同理,使脚本可从任意工作目录运行。

### 2.4 底物映射依赖不存在的 full_substrate_mapping.csv(第 445–452、653 行)
`main()` 实际调用 `load_substrate_mapping()`,读取不存在的文件 → 立刻 `FileNotFoundError`,且列名 `epsd_id/ensp/ensg` 也与任何现有文件不符。
**修正:** 见 §4.2,改为从现有 `mapping_epsd_to_gene.csv`(+ `kinase_substrate_pairs_detailed.csv` 补充)构建 `epsd → uniprot/gene_symbol`,再用 `mygene` 做 UniProt/symbol → ENSG(§4.4),彻底移除对 `full_substrate_mapping.csv` 和 `get_epsd_to_ensp_reverse`/`load_ensg_from_copheeksa` 这条断链的依赖。

### 2.5 激酶列表文件不存在(第 622、630 行)
`model_kinase_list.txt` 全仓库没有。
**修正:** 见 §4.3,改为从预测文件的 `kinase` 列动态取唯一激酶(最贴合"本次预测实际用到的激酶"),不依赖外部清单。

## 3. 数据流一致性问题(P1,影响正确性/健壮性)

### 3.1 `substrate_gencode_map` 的键与查询不一致(第 656–659 vs 501 行)
当前以 `ensp` 为键(第 659 行 `substrate_gencode_map[ensp] = ensg`),`calculate_correlations` 用 `substrate_gencode_map.get(substrate_ensp)`(第 501 行)。一旦 §2.4 改为 EPSD→ENSG 直连,`substrate_ensp` 可能为空串,大量底物被静默 `skip_substrate`。
**修正:** 明确一条主键(建议以 `epsd_id` 为主键直接映射到 ENSG),`ks_pairs` 与 `calculate_correlations` 同步改用同一键,避免 ensp 缺失导致的漏算;保留 `substrate_ensp` 仅作溯源列。

### 3.2 版本号处理(第 331–339、466–467、486–514 行)
`mygene` 返回的 ENSG 无版本号(`ENSG00000160791`),而 GTEx bed 表达矩阵第一列通常带版本号,代码已实现 `gene_nover_to_full` 双向匹配,方向正确。
**修正:** 保证 §4 产出的 kinase/substrate ENSG 统一为"无版本号",再依赖现有去版本号匹配即可;在映射保存表中额外记录 `has_version` 以便排查。

### 3.3 表达矩阵来源与 gene_id 匹配(第 342–408 行)
GTEx v11 eQTL bed 的第 4 列(索引 3)是 `chr-start-end-gene_id` 风格的 gene_id(形如 `ENSG00000239949.1`)。当前用 `parts[3]` 且做去版本号集合匹配,逻辑可用,但**前提是目录真实存在**(§2.3 修正后指向用户给定路径)。
**修正:**
- 若目录不存在,直接 `logging.error` 并 `sys.exit`,而非空跑到 §4 才失败。
- 组织数 `max_tissues`(第 299、702 行默认 10/30)应显式说明,并建议允许全部组织或做成参数,避免样本量不足导致相关性统计不稳。

### 3.4 相关性样本口径(第 524–529 行)
把不同组织的样本堆叠成一个 `[sample_tissue, gene]` 矩阵再整体做 Pearson,会引入组织间批次效应(辛普森悖论),显著性可能被高估。
**修正建议(需与使用者确认):** 至少**分组织分别算相关再合并/元分析**,或在结果里保留 `tissue` 维度。当前"全局合并"作为快速版可保留,但需在输出 `note`/列名里标注口径,并在计划评审时决定是否升级为按组织分层。

## 4. 具体修正方案

### 4.1 预测解析(重写 `build_ks_pairs_from_predictions`)
1. `pd.read_csv(PREDICTIONS_FILE)`(默认改 `prediction/kinase_substrate_high_conf.csv`)。
2. 用 `site` 正则 `^(EP\d+)_([STY])(\d+)$` 解析出 `epsd_id / aa / position`。
3. 按真实列 `probability` 排序取 `top_k`(默认下调,如 20000;high_conf 全集也可)。
4. 输出 `{'kinase','substrate_epsd','substrate_ensp','position','probability'}`。

### 4.2 底物映射(EPSD → ENSG)
主链路改为:
- `epsd_id → uniprot_id`:取 `origin_data/mapping_epsd_to_gene.csv`,缺失的用 `kinase_substrate_pairs_detailed.csv` 的 `UniProt` 列补齐。
- `uniprot_id → ENSG`:复用 §4.4 的 `mygene` 两步映射中"UniProt→GENCODE"这一步(与 `kinase_names_to_gencode` 的 Step2 相同)。
- 产出 `substrate_gencode_map: {epsd_id: ensg(无版本)}`,并落盘 `substrate_gencode_mapping.csv`(列:`epsd_id, uniprot_id, gene_symbol, ensg_id`)。
- 删除/停用 `load_substrate_mapping`、`get_epsd_to_ensp_reverse`、`load_ensg_from_copheeksa` 这条依赖 `full_substrate_mapping.csv`/`CoPheeKSA` 的旧链(至少从 `main()` 移除调用)。

### 4.3 激酶列表(替代缺失的 model_kinase_list.txt)
- 首选:从预测结果的 `kinase` 列取唯一激酶名(与本次分析范围严格一致)。
- 若仍需外部清单,再约定一个真实路径,并加 `os.path.exists` 保护。
- 激酶名标准化优先复用仓库已有工具:`data_prep/kinase_names.py`(如 `KinaseNamer`/别名表)与 `origin_data/kinase_alias_map.csv`;脚本内的 `normalize_kinase_names` 手写字典作为兜底,不要作为唯一来源。

### 4.4 激酶名 → ENSG(保留 `kinase_names_to_gencode`)
- 现有两步"基因名→UniProt→GENCODE"逻辑本身可用;仅把路径参数化并加"结果落盘 + 命中数告警"。
- 建议对 `mygene` 结果做本地缓存(如 `aging_analysis/gtex/data/mygene_cache.csv`),避免每次联网重跑。

## 5. 代码质量 / 次要项(P2)

- 第 13 行 `import mygene`:若最终激酶映射仍走 mygene 则保留,否则随 §4 调整。
- 第 58 `get_all_tissues`、第 17 `download_gtex_expression`:仅服务 API 分支;本地分支下属死代码,建议移到独立文件或加开关,不要与本地主流程混在一起。
- 第 257 行函数默认值与第 620 行常量保持单一来源(都从 `PROJECT_ROOT` 派生),避免再次复数/单数不一致。
- 统一 `sys.exit(1)`(需 `import sys`)。
- 顶部补一段路径常量集中定义区,所有输入/输出路径只在此处出现一次。

## 6. 落地步骤(建议顺序)

1. 加 `PROJECT_ROOT` 与集中路径常量区,替换所有相对路径(§2.3)。
2. 重写 `build_ks_pairs_from_predictions` 列名与 site 解析(§2.1、§4.1)。
3. 重写底物映射链,移除对不存在文件的依赖(§2.4、§4.2)。
4. 激酶列表改从预测取(§2.5、§4.3)。
5. 对齐 `substrate_gencode_map` 主键与相关性查询键(§3.1)。
6. 输入存在性前置校验 + 表达目录缺失即退出(§3.3)。
7. 清理死代码/次要项(§5)。
8. 冒烟测试(§7)。

## 7. 验证清单

- [ ] 从**非项目根目录**运行脚本,路径仍正确。
- [ ] 读入预测后 `ks_pairs` 非空,且 `substrate_epsd` 命中率、`substrate_ensp`/ENSG 命中率有明确日志计数。
- [ ] 底物 ENSG 映射覆盖率打印(映射成功数 / 唯一 EPSD 数),对照 §1 的约 64% 基线。
- [ ] 表达矩阵缺失时给出清晰报错并退出,不再空跑。
- [ ] `gtex_correlation_results.csv` 生成,列含 `kinase, substrate, correlation, p_value, p_value_adj, significant, n_samples`,且 `significant` 有合理分布(非全 True/全 False)。
- [ ] 抽查若干对,人工核对 EPSD→UniProt→ENSG→表达值链路无错位。

## 8. 需要与使用者确认的决策点

1. **预测输入用全集还是高置信子集?** 建议默认 `kinase_substrate_high_conf.csv`。
2. **相关性是否按组织分层计算?**(§3.4,影响统计有效性)
3. **GTEx v11 bed.gz 的实际存放路径**(仓库中不存在 `expression_matrices/…`,需确认已下载位置或加入下载步骤)。
4. **是否接受引入 `data_prep/kinase_names.py` 作为激酶名标准化的唯一来源**,替换脚本内手写字典。
