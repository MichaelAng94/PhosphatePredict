#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P0 核心信号网络：现有模型预测 + 已知关系 + 文献等级 + GTEx / GEO / SenNet 证据。

只读现有结果，不重建图、不改模型、不改预测文件。核心边为现有预测中
probability >= 阈值（默认 0.5）的激酶–位点对；证据按位点或关系级左连接，
缺失保持空白，不写 0。

输出：network/results/core_edges.csv.gz          稀疏核心边表
      network/results/gtex_site_tissue.csv.gz    核心位点的逐组织 GTEx r
      network/results/core_network_summary.json  规模与覆盖率
      network/results/data_dictionary.md         字段语义
用法（WSL 项目根目录）：python3 network/build_signal_network.py [--prob-threshold 0.5]
"""

import argparse
import gzip
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (str(PROJECT_ROOT / 'data_prep'),):
    if p not in sys.path:
        sys.path.insert(0, p)

from kinase_names import KinaseNamer

NAMER = KinaseNamer.load()

LOG_PATH = str(PROJECT_ROOT / f"logs/build_signal_network_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
(Path(LOG_PATH).parent).mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler(LOG_PATH, mode='a', encoding='utf-8'), logging.StreamHandler()],
)
log = logging.getLogger(__name__)

PRED_PATH = str(PROJECT_ROOT / 'prediction/kinase_substrate_predictions.csv')
EPSD_GENE_MAP = str(PROJECT_ROOT / 'origin_data/mapping_epsd_to_gene.csv')
EPSD_PAIRS = str(PROJECT_ROOT / 'origin_data/kinase_substrate_pairs_detailed.csv')
PSP_PATH = str(PROJECT_ROOT / 'origin_data/PhosphoSitePlus.txt')
GTEX_PATH = str(PROJECT_ROOT / 'aging_analysis/gtex/gtex_correlation_results.csv')
GTEX_EXTRA_PATH = str(PROJECT_ROOT / 'aging_analysis/gtex/gtex_correlation_results_extra.csv')
GEO_PATH = str(PROJECT_ROOT / 'aging_analysis/step3_results/kinase_substrate_aging_scores.csv')
SENNET_PATH = str(PROJECT_ROOT / 'aging_analysis/step4_results/sennet_relation_summary.csv')
OUT_DIR = PROJECT_ROOT / 'network/results'


def load_predictions(path: str, threshold: float) -> pd.DataFrame:
    parts = []
    n_total = 0
    for chunk in pd.read_csv(path, chunksize=1_000_000):
        n_total += len(chunk)
        parts.append(chunk[chunk['probability'] >= threshold])
    df = pd.concat(parts, ignore_index=True)
    log.info(f"预测总行 {n_total:,}，probability >= {threshold} 保留 {len(df):,}")
    split = df['site'].str.rsplit('_', n=1, expand=True)
    df['substrate_epsd'] = split[0]
    token = split[1]
    df['residue'] = token.str[0]
    df['position'] = token.str[1:].astype(int)
    return df[['kinase', 'substrate_epsd', 'position', 'residue', 'site', 'probability']]


def epsd_gene_map() -> pd.DataFrame:
    """EPSD -> 基因符号：先取 mapping_epsd_to_gene 的已映射符号，其次用 Total.fasta 头部
    UniProt accession 经 hgnc_complete_set 补齐（仅人类编码基因），最后用 Total.fasta
    头部的基因名与 HGNC 符号比对，命中的记为同源映射（gene_source=ortholog）。"""
    base = pd.read_csv(EPSD_GENE_MAP, dtype=str)[['epsd_id', 'uniprot_id', 'gene_symbol']]
    epsd_to_uniprot = {e: u for e, u in zip(base['epsd_id'], base['uniprot_id']) if isinstance(u, str) and u}
    epsd_to_header_gene = {}

    with open(PROJECT_ROOT / 'origin_data/Total.fasta') as f:
        for line in f:
            if line.startswith('>'):
                parts = line[1:].split()[0].split('|')
                if len(parts) >= 2 and parts[0] not in epsd_to_uniprot:
                    epsd_to_uniprot[parts[0]] = parts[1]
                if len(parts) >= 3 and parts[2]:
                    epsd_to_header_gene.setdefault(parts[0], parts[2])
    log.info(f"EPSD -> UniProt 覆盖 {len(epsd_to_uniprot):,} 个蛋白；头部基因名 "
             f"{len(epsd_to_header_gene):,} 个")

    hgnc = pd.read_csv(PROJECT_ROOT / 'origin_data/hgnc_complete_set.txt', sep='\t', dtype=str,
                       usecols=['symbol', 'uniprot_ids', 'locus_group'])
    hgnc = hgnc[hgnc['locus_group'].astype(str).str.contains('protein-coding', na=False)]
    acc_to_gene = {}
    for sym, accs in zip(hgnc['symbol'], hgnc['uniprot_ids']):
        if not isinstance(accs, str):
            continue
        for acc in accs.split('|'):
            acc_to_gene.setdefault(acc.strip(), sym)
    log.info(f"HGNC UniProt 索引 {len(acc_to_gene):,} 个 accession")

    hgnc_symbols = set(hgnc['symbol'].dropna())
    curated = {e: g for e, g in zip(base['epsd_id'], base['gene_symbol']) if isinstance(g, str) and g}
    rows = []
    for epsd, acc in epsd_to_uniprot.items():
        gene, source = curated.get(epsd, ''), 'epsd_map'
        if not gene:
            gene, source = acc_to_gene.get(acc, ''), 'hgnc'
        if not gene:
            raw = epsd_to_header_gene.get(epsd, '')
            if raw and raw.upper() in hgnc_symbols:
                gene, source = raw.upper(), 'ortholog'
        rows.append({'substrate_epsd': epsd,
                     'substrate_gene': gene or '',
                     'gene_source': source if gene else '',
                     'gene_is_ortholog': source == 'ortholog' and bool(gene)})
    return pd.DataFrame(rows)


def known_relation_index() -> dict:
    """(规范激酶名, 位点) -> 来源集合。位点键与预测 site 列同构：<EPSD>_<残基><位置>。"""
    sources = {}

    def add(kinase, epsd, token, source):
        namer_kinase = NAMER.canonical(kinase, semantics='symbol')
        if not namer_kinase or not isinstance(epsd, str) or not epsd:
            return
        sources.setdefault((namer_kinase, f"{epsd.strip()}_{str(token).strip()}"), set()).add(source)

    pairs = pd.read_csv(EPSD_PAIRS, dtype=str)
    for k, e, pos, src in zip(pairs['Kinase'], pairs['EPSD_ID'], pairs['Position'], pairs['Source']):
        add(k, e, pos, f"EPSD:{src}")

    psp = pd.read_csv(PSP_PATH, sep='\t', dtype=str)
    for k, e, pos in zip(psp['Kinase'], psp['EPSD ID'], psp['Position']):
        add(k, e, pos, 'PSP')
    log.info(f"已知关系位点键 {len(sources):,}")
    return sources


def gtex_site_tissue(core_sites: set) -> tuple:
    cols = ['kinase', 'substrate_epsd', 'position', 'tissue', 'correlation', 'p_value_adj', 'significant', 'n_samples']
    parts = [pd.read_csv(p, usecols=cols) for p in (GTEX_PATH, GTEX_EXTRA_PATH) if Path(p).exists()]
    g = pd.concat(parts, ignore_index=True)
    key = list(zip(g['kinase'], g['substrate_epsd'], g['position']))
    g = g[[k in core_sites for k in key]].copy()
    g['significant'] = g['significant'].astype(str).str.lower().eq('true')
    log.info(f"GTEx 命中核心边 {len(g):,} 行，组织 {g['tissue'].nunique()}，位点 "
             f"{g.groupby(['kinase', 'substrate_epsd', 'position']).ngroups:,}")

    grp = g.groupby(['kinase', 'substrate_epsd', 'position'], sort=False)
    agg = pd.DataFrame({
        'gtex_n_tissue': grp.size(),
        'gtex_r_median': grp['correlation'].median(),
        'gtex_n_sig': grp['significant'].sum(),
    })
    idx = grp['correlation'].apply(lambda s: s.abs().idxmax())
    top = g.loc[idx, ['kinase', 'substrate_epsd', 'position', 'correlation', 'tissue']].set_index(
        ['kinase', 'substrate_epsd', 'position'])
    agg['gtex_r_max_abs'] = top['correlation'].abs()
    agg['gtex_max_tissue'] = top['tissue']
    return agg.reset_index(), g


def geo_site_evidence() -> pd.DataFrame:
    geo = pd.read_csv(GEO_PATH)
    keep = ['kinase', 'site', 'n_supported', 'n_conflict', 'consistency', 'mean_r_prod',
            'n_supported_tissue', 'consistency_tissue', 'total_score', 'in_aging_core']
    geo = geo[keep].drop_duplicates(['kinase', 'site'])
    log.info(f"GEO 位点级摘要 {len(geo):,} 行")
    return geo.rename(columns={c: f"geo_{c}" for c in keep if c not in ('kinase', 'site')})


def sennet_relation_evidence() -> pd.DataFrame:
    s = pd.read_csv(SENNET_PATH, usecols=['kinase_canon', 'substrate_gene', 'r', 'r_adj', 'sup', 'n', 'lit'])
    s = s.drop_duplicates(['kinase_canon', 'substrate_gene'])
    log.info(f"SenNet 关系级 {len(s):,} 行，文献等级 " + str(s['lit'].value_counts().to_dict()))
    return s.rename(columns={'kinase_canon': 'kinase', 'substrate_gene': 'substrate_gene',
                             'r': 'sennet_r', 'r_adj': 'sennet_r_adj', 'sup': 'sennet_sup',
                             'n': 'sennet_n', 'lit': 'lit_grade'})


def write_dictionary(path: Path, threshold: float) -> None:
    text = f"""# 核心信号网络数据字典

生成脚本：`network/build_signal_network.py`；核心边阈值 probability >= {threshold}；缺失证据保持空白，不填 0。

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
"""
    path.write_text(text, encoding='utf-8')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--prob-threshold', type=float, default=0.5)
    ap.add_argument('--pred', default=PRED_PATH)
    ap.add_argument('--out-dir', default=str(OUT_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    edges = load_predictions(args.pred, args.prob_threshold)

    gene = epsd_gene_map()
    edges = edges.merge(gene, on='substrate_epsd', how='left')
    edges['gene_is_ortholog'] = edges['gene_is_ortholog'].fillna(False)
    log.info(f"基因符号覆盖 {edges['substrate_gene'].ne('').mean():.1%}；同源映射边 "
             f"{int(edges['gene_is_ortholog'].sum()):,}")

    known = known_relation_index()
    key_pairs = list(zip(edges['kinase'], edges['site']))
    edges['known_sources'] = [';'.join(sorted(known[k])) if k in known else '' for k in key_pairs]
    edges['is_known'] = edges['known_sources'].ne('')
    edges['human_gene_mapped'] = edges['gene_source'].isin(['epsd_map', 'hgnc'])

    core_sites = set(zip(edges['kinase'], edges['substrate_epsd'], edges['position']))
    gtex_agg, gtex_long = gtex_site_tissue(core_sites)

    edges = edges.merge(gtex_agg, on=['kinase', 'substrate_epsd', 'position'], how='left')
    edges = edges.merge(geo_site_evidence(), on=['kinase', 'site'], how='left')
    edges = edges.merge(sennet_relation_evidence(), on=['kinase', 'substrate_gene'], how='left')
    edges['lit_grade'] = edges['lit_grade'].fillna('').replace('na', '')
    ortho = edges['gene_is_ortholog'].astype(bool)
    for c in ('sennet_r', 'sennet_r_adj', 'sennet_sup', 'sennet_n'):
        if c in edges.columns:
            edges.loc[ortho, c] = np.nan
    edges.loc[ortho, 'lit_grade'] = ''

    edges = edges.sort_values('probability', ascending=False).reset_index(drop=True)
    edges_path = out_dir / 'core_edges.csv.gz'
    edges.to_csv(edges_path, index=False, compression='gzip')

    gtex_long = gtex_long.copy()
    site_lookup = edges[['kinase', 'substrate_epsd', 'position', 'site', 'residue']].drop_duplicates(
        ['kinase', 'substrate_epsd', 'position'])
    gtex_long = gtex_long.merge(site_lookup, on=['kinase', 'substrate_epsd', 'position'], how='left')
    gtex_long = gtex_long[['kinase', 'substrate_epsd', 'position', 'residue', 'site', 'tissue',
                           'correlation', 'p_value_adj', 'significant', 'n_samples']]
    gtex_long.to_csv(out_dir / 'gtex_site_tissue.csv.gz', index=False, compression='gzip')

    summary = {
        'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'prob_threshold': args.prob_threshold,
        'n_edges': int(len(edges)),
        'n_kinases': int(edges['kinase'].nunique()),
        'n_sites': int(edges['site'].nunique()),
        'n_substrates': int(edges['substrate_epsd'].nunique()),
        'gene_symbol_coverage': round(float(edges['substrate_gene'].ne('').mean()), 4),
        'gene_source_counts': edges['gene_source'].fillna('').replace('', 'unmapped').value_counts().to_dict(),
        'human_gene_mapped_edges': int(edges['human_gene_mapped'].sum()),
        'ortholog_gene_edges': int(edges['gene_is_ortholog'].sum()),
        'gene_mapped_any_edges': int(edges['substrate_gene'].ne('').sum()),
        'n_known_edges': int(edges['is_known'].sum()),
        'lit_grade_counts': edges['lit_grade'].value_counts(dropna=False).to_dict(),
        'residue_counts': edges['residue'].value_counts().to_dict(),
        'gtex_edge_coverage': round(float(edges['gtex_n_tissue'].notna().mean()), 4),
        'geo_edge_coverage': round(float(edges['geo_total_score'].notna().mean()), 4),
        'sennet_edge_coverage': round(float(edges['sennet_n'].notna().mean()), 4),
        'gtex_tissue_rows': int(len(gtex_long)),
    }
    (out_dir / 'core_network_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                       encoding='utf-8')
    write_dictionary(out_dir / 'data_dictionary.md', args.prob_threshold)

    log.info(f"核心边 {len(edges):,}；激酶 {summary['n_kinases']}；位点 {summary['n_sites']:,}；"
             f"已知关系边 {summary['n_known_edges']:,}；GTEx 覆盖 {summary['gtex_edge_coverage']:.1%}")
    log.info(f"输出目录 {out_dir}；日志 {LOG_PATH}")


if __name__ == '__main__':
    main()
