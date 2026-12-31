# 核心信号网络数据字典

生成脚本：`network/build_signal_network.py`；核心边阈值 probability >= 0.5；缺失证据保持空白，不填 0。

## core_edges.csv.gz

| 字段 | 含义 |
|---|---|
| kinase | 模型激酶节点名（建图归一后的规范名） |
| substrate_epsd | 底物 EPSD 蛋白 ID |
| substrate_gene | EPSD → HGNC 基因符号：先取 `origin_data/mapping_epsd_to_gene.csv`，其余用 `Total.fasta` 头部 UniProt accession 经 `hgnc_complete_set.txt` 补齐 |
| gene_source / human_gene_mapped | 符号来源（epsd_map / hgnc / ortholog / 空）；能否直接对应人类编码基因（epsd_map、hgnc）。ortholog 表示该蛋白为非人类 EPSD 蛋白，用 `Total.fasta` 头部基因名大写后与 HGNC 符号匹配推断的人类同源符号 |
| gene_is_ortholog | 是否为上述推断的同源映射；这类边的基因符号与位点编号都不是人类原始记录，引用时需标注 |
| position / residue / site | 位点编号、残基类型、`<EPSD>_<残基><编号>` 位点键 |
| probability | 现有模型输出，不重算、不校准 |
| is_known / known_sources | 是否出现在 EPSD 汇总或 PSP 的已知关系表中；来源列表 |
| lit_grade | 关系级文献等级 A/B/D，取自 `sennet_relation_summary.csv`，仅 13 条核心关系有值 |
| gtex_* | 该激酶–位点对在 GTEx 共表达：组织数、r 中位数、|r| 最大组织及其 |r|、显著组织数；覆盖主结果 30 组织 + 扩展 20 组织 |
| geo_* | `step3_results/kinase_substrate_aging_scores.csv` 的位点级 GEO 老化证据 |
| sennet_* | `step4_results/sennet_relation_summary.csv` 的关系级 SenNet 共表达 |

## gtex_site_tissue.csv.gz

`kinase, substrate_epsd, position, residue, site, tissue, correlation, p_value_adj, significant, n_samples`，仅核心边位点。

## 口径

- 核心边只来自现有预测文件；未加入新位点，未改动模型、图与 checkpoint。
- GTEx 为独立共表达证据，GEO 为老化相关证据，SenNet 为肺单核共表达证据；三者语义不同，不合成总分。
- `lit_grade` 只覆盖 13 条人工复核关系，其余核心边为 `na`，不代表无文献。
- `gene_source=ortholog` 的边来自非人类 EPSD 蛋白；同源符号仅用于检索对齐，不能当作人类位点。

<!-- extension-section -->
## 扩展层（extension_edges.csv.gz / extension_sites.csv.gz）

生成脚本：`network/build_extension_layer.py`；生成时间 2026-12-31 18:34:11。
扩展层按计划 §4.2 只包含观测位点、已知关系与外部方法/语境证据，**不包含离图模型边**。

### 位点层级（origin_data/expanded/site_tiers.csv.gz）

| 层级 | 含义 | 数量 |
|---|---|---|
| A | 旧图内位点（现有预测覆盖） | 11,354 |
| B | 观测位点中不在旧图的部分（扩展节点） | 36,572 |
| C | 仅来自 KinoPlex 结构可磷酸化预测（结构候选，不作扩展节点） | 403,300 |

### extension_edges.csv.gz

| 字段 | 含义 |
|---|---|
| kinase / kinase_raw / in_model_library | 已知关系里的激酶规范名（`KinaseNamer` 按 KinBase 语义归一，与 PSP/EPSD/UniProt 注释的命名习惯一致）；来源库原始写法；是否属于模型激酶库。泛称（`PKA_GROUP`、`PKC`、`AMPK` 等）归一为家族节点 `FAMILY_*`，不代表某个具体激酶；未命中别名表的写法保留原样，可据 kinase_raw 回溯 |
| substrate_epsd / substrate_gene / gene_source / gene_is_ortholog | 底物 EPSD 蛋白、基因符号与来源（epsd_map / hgnc / ortholog / 空）；ortholog 为非人类蛋白按 `Total.fasta` 头部基因名匹配 HGNC 推断的同源符号 |
| position / residue / site | 位点编号、残基类型、`<EPSD>_<残基><编号>` 位点键 |
| site_tier / in_old_graph | 位点层级与是否在旧图内 |
| edge_source / known_sources | 边来源固定为 observed；具体证据来源（PSP / EPSD / UniProt:MOD_RES） |
| n_kinase_labels | 该位点已知激酶注释条数 |
| in_core_network / core_probability | 该激酶–位点对是否已在核心网络（probability ≥ 0.5）及其概率；空白表示不在核心网络 |
| site_sources | 位点级来源串，含 KinoPlex / AFK 时说明该位点另有结构或外部方法支持 |
| gtex_* / geo_* / sennet_* / lit_grade | 语境与文献证据，语义同 core_edges.csv.gz；缺失保持空白。GTEx、GEO、SenNet 已并入 2026-12-31 补充运行（`gtex_correlation_results_ext.csv`、`kinase_substrate_aging_scores_ext.csv`、`sennet_relation_summary_ext.csv`），覆盖预测对之外的那部分扩展边 |

### extension_sites.csv.gz

`site_key, uniprot, position, residue, epsd_id, substrate_gene, tier, in_old_graph, sources,
has_uniprot_modres, has_psp, has_epsd, has_kinoplex, has_afk, has_kinase_label, n_kinase_labels,
n_known_kinases, in_extension_edges, has_protein_feature`。

### 口径

- 观测位点 47,926 个，其中 12,485 个至少有一条已知关系；
  已知关系边 18,737 条，涉及 478 个激酶（模型库内 374 个）。
- KinoPlex、AFK 只作为位点级证据，不产生激酶关系、不与模型概率合成总分。
- 位点带激酶标签仅说明存在注释，不代表全部激酶关系已知。
- `gene_source=ortholog` 的边不继承 SenNet 与文献等级（人类肺共表达与人工资讯不适用于非人类同源蛋白），其余语境字段照常。
- 来源库里的 `AUTOCATALYSIS` 等非激酶写法不入边（本层剔除 1,072 条来源记录）。
- 离图模型边（`offgraph_*`）产出但未接入本层，见 `evaluation_report.md`。
