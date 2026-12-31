# 核心信号网络数据字典

生成脚本：`network/build_signal_network.py`；核心边阈值 probability >= 0.5；缺失证据保持空白，不填 0。

## core_edges.csv.gz

| 字段 | 含义 |
|---|---|
| kinase | 模型激酶节点名（建图归一后的规范名） |
| substrate_epsd | 底物 EPSD 蛋白 ID |
| substrate_gene | EPSD → HGNC 基因符号：先取 `origin_data/mapping_epsd_to_gene.csv`，其余用 `Total.fasta` 头部 UniProt accession 经 `hgnc_complete_set.txt` 补齐 |
| gene_source / human_gene_mapped | 符号来源（epsd_map / hgnc / 空）；能否映射到人类编码基因。未映射者多为非人类 EPSD 蛋白，保留但标记 |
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
- `lit_grade` 只覆盖 13 条人工复核关系；其余核心边为 `na`，不代表无文献。
