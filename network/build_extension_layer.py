#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
扩展层网络：观测位点（tier A+B）+ 已知激酶–位点关系 + 外部方法/语境证据。

按最新计划 §4.2，扩展层不包含模型派生的离图边；KinoPlex、AFK 只作为位点级证据列，
不与模型概率合成总分。已知关系来自 EPSD 汇总、PSP 与 UniProt MOD_RES 的激酶注释。
输出：network/results/extension_sites.csv.gz、extension_edges.csv.gz、extension_summary.json
用法（WSL 项目根目录）：python3 network/build_extension_layer.py
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (str(PROJECT_ROOT), str(PROJECT_ROOT / 'data_prep'), str(PROJECT_ROOT / 'network')):
    if p not in sys.path:
        sys.path.insert(0, p)

import build_signal_network as bsn

LOG_PATH = PROJECT_ROOT / f"logs/build_extension_layer_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

TIERS_PATH = PROJECT_ROOT / 'origin_data/expanded/site_tiers.csv.gz'
UNIPROT_PHOSPHO = PROJECT_ROOT / 'prediction/uniprot_phosphorylation.tsv'
EPSD_PAIRS = PROJECT_ROOT / 'origin_data/kinase_substrate_pairs_detailed.csv'
PSP_PATH = PROJECT_ROOT / 'origin_data/PhosphoSitePlus.txt'
CORE_EDGES = PROJECT_ROOT / 'network/results/core_edges.csv.gz'
GTEX_EXT = PROJECT_ROOT / 'aging_analysis/gtex/gtex_correlation_results_ext.csv'
GEO_EXT = PROJECT_ROOT / 'aging_analysis/step3_results/kinase_substrate_aging_scores_ext.csv'
SENNET_EXT = PROJECT_ROOT / 'aging_analysis/step4_results/sennet_relation_summary_ext.csv'
OUT_DIR = PROJECT_ROOT / 'network/results'

log = logging.getLogger('extension')

PSEUDO_KINASES = {'AUTOCATALYSIS', 'UNASSIGNED', 'N/A', '-', 'NONE'}
PSEUDO_KINASES_DROPPED = [0]


def setup_log() -> None:
    log.handlers.clear()
    log.setLevel(logging.INFO)
    log.propagate = False
    fmt = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    for h in (logging.FileHandler(LOG_PATH, mode='a', encoding='utf-8'), logging.StreamHandler()):
        h.setFormatter(fmt)
        log.addHandler(h)
    for h in list(logging.getLogger().handlers):
        logging.getLogger().removeHandler(h)


def load_sites() -> pd.DataFrame:
    t = pd.read_csv(TIERS_PATH, dtype=str, low_memory=False)
    t = t[t['tier'].isin(['A', 'B'])].copy()
    t['in_old_graph'] = t['in_old_graph'].astype(str).str.lower().eq('true')
    t['n_kinase_labels'] = pd.to_numeric(t['n_kinase_labels'], errors='coerce').fillna(0).astype(int)
    log.info(f"观测位点 {len(t):,}（A {int(t['tier'].eq('A').sum()):,} / B {int(t['tier'].eq('B').sum()):,}）")
    return t


def observed_relations(sites: pd.DataFrame) -> dict:
    """(规范激酶名, site_key) -> 来源集合；只保留观测位点上的关系。"""
    namer = bsn.NAMER
    valid = set(sites['site_key'])

    def add(out: dict, kinase, site_key, source) -> None:
        if str(kinase).strip().upper() in PSEUDO_KINASES:
            if site_key in valid:
                PSEUDO_KINASES_DROPPED[0] += 1
            return
        kin = namer.canonical(kinase, semantics='kinbase')
        if kin and site_key in valid:
            out.setdefault((kin, site_key), set()).add(source)
            raw_map.setdefault((kin, site_key), set()).add(str(kinase).strip())

    out, raw_map = {}, {}
    pairs = pd.read_csv(EPSD_PAIRS, dtype=str)
    for k, e, pos, src in zip(pairs['Kinase'], pairs['EPSD_ID'], pairs['Position'], pairs['Source']):
        if isinstance(e, str) and isinstance(pos, str):
            add(out, k, f"{e.strip()}_{pos.strip()}", f"EPSD:{src}")

    psp = pd.read_csv(PSP_PATH, sep='\t', dtype=str)
    for k, e, pos in zip(psp['Kinase'], psp['EPSD ID'], psp['Position']):
        if isinstance(e, str) and isinstance(pos, str):
            add(out, k, f"{e.strip()}_{pos.strip()}", 'PSP')

    acc_pos = {(u, int(p)): s for u, p, s in zip(sites['uniprot'], sites['position'], sites['site_key'])
               if isinstance(u, str) and str(p).isdigit()}
    up = pd.read_csv(UNIPROT_PHOSPHO, sep='\t', dtype=str)
    for u, p, aa, kin in zip(up['UniProt'], up['Position'], up['AA'], up['Kinase']):
        if not isinstance(kin, str) or not kin.strip() or not str(p).isdigit():
            continue
        key = acc_pos.get((str(u).strip(), int(p)))
        if key:
            add(out, kin, key, 'UniProt:MOD_RES')
    log.info(f"观测位点上的已知关系 {len(out):,} 对")
    return out, raw_map


def gtex_evidence(core_sites: set) -> pd.DataFrame:
    """GTEx 位点级摘要；把 12-31 补充运行的分组织结果并入后再聚合，口径同 build_signal_network。"""
    agg, raw = bsn.gtex_site_tissue(core_sites)
    if not GTEX_EXT.exists():
        return agg
    cols = ['kinase', 'substrate_epsd', 'position', 'tissue', 'correlation', 'p_value_adj',
            'significant', 'n_samples']
    ext = pd.read_csv(GTEX_EXT, usecols=cols)
    key = list(zip(ext['kinase'], ext['substrate_epsd'], ext['position']))
    ext = ext[[k in core_sites for k in key]].copy()
    if ext.empty:
        return agg
    ext['significant'] = ext['significant'].astype(str).str.lower().eq('true')
    log.info(f"GTEx 补充结果命中 {len(ext):,} 行，组织 {ext['tissue'].nunique()}")
    g = pd.concat([raw, ext], ignore_index=True)
    grp = g.groupby(['kinase', 'substrate_epsd', 'position'], sort=False)
    out = pd.DataFrame({
        'gtex_n_tissue': grp.size(),
        'gtex_r_median': grp['correlation'].median(),
        'gtex_n_sig': grp['significant'].sum(),
    })
    idx = grp['correlation'].apply(lambda s: s.abs().idxmax())
    top = g.loc[idx, ['kinase', 'substrate_epsd', 'position', 'correlation', 'tissue']].set_index(
        ['kinase', 'substrate_epsd', 'position'])
    out['gtex_r_max_abs'] = top['correlation'].abs()
    out['gtex_max_tissue'] = top['tissue']
    return out.reset_index()


def geo_evidence() -> pd.DataFrame:
    """GEO 位点级证据；主评分与 12-31 补充评分合并，同一 (激酶, 位点) 以主评分为准。"""
    geo = bsn.geo_site_evidence()
    if not GEO_EXT.exists():
        return geo
    keep = ['kinase', 'site', 'n_supported', 'n_conflict', 'consistency', 'mean_r_prod',
            'n_supported_tissue', 'consistency_tissue', 'total_score', 'in_aging_core']
    ext = pd.read_csv(GEO_EXT, usecols=keep)
    log.info(f"GEO 补充结果 {len(ext):,} 行")
    ext = ext.rename(columns={c: f"geo_{c}" for c in keep if c not in ('kinase', 'site')})
    return pd.concat([geo, ext], ignore_index=True).drop_duplicates(['kinase', 'site'])


def sennet_evidence() -> pd.DataFrame:
    """SenNet 关系级证据；主摘要与 12-31 补充关系合并，同一关系以主摘要为准。"""
    senn = bsn.sennet_relation_evidence()
    if not SENNET_EXT.exists():
        return senn
    ext = pd.read_csv(SENNET_EXT, usecols=['kinase_canon', 'substrate_gene', 'r', 'r_adj', 'sup', 'n', 'lit'])
    log.info(f"SenNet 补充结果 {len(ext):,} 个关系")
    ext = ext.rename(columns={'kinase_canon': 'kinase', 'r': 'sennet_r', 'r_adj': 'sennet_r_adj',
                              'sup': 'sennet_sup', 'n': 'sennet_n', 'lit': 'lit_grade'})
    return pd.concat([senn, ext], ignore_index=True).drop_duplicates(['kinase', 'substrate_gene'])


def update_dictionary(summary: dict) -> None:
    path = OUT_DIR / 'data_dictionary.md'
    marker = '<!-- extension-section -->'
    base = path.read_text(encoding='utf-8') if path.exists() else '# 信号网络数据字典\n'
    if marker in base:
        base = base.split(marker)[0].rstrip()
    text = f"""{marker}
## 扩展层（extension_edges.csv.gz / extension_sites.csv.gz）

生成脚本：`network/build_extension_layer.py`；生成时间 {summary['generated_at']}。
扩展层按计划 §4.2 只包含观测位点、已知关系与外部方法/语境证据，**不包含离图模型边**。

### 位点层级（origin_data/expanded/site_tiers.csv.gz）

| 层级 | 含义 | 数量 |
|---|---|---|
| A | 旧图内位点（现有预测覆盖） | {summary['n_sites_by_tier'].get('A', 0):,} |
| B | 观测位点中不在旧图的部分（扩展节点） | {summary['n_sites_by_tier'].get('B', 0):,} |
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

- 观测位点 {summary['n_sites']:,} 个，其中 {summary['n_sites_with_known_kinase']:,} 个至少有一条已知关系；
  已知关系边 {summary['n_edges']:,} 条，涉及 {summary['n_kinases']} 个激酶（模型库内 {summary['n_kinases_in_model_library']} 个）。
- KinoPlex、AFK 只作为位点级证据，不产生激酶关系、不与模型概率合成总分。
- 位点带激酶标签仅说明存在注释，不代表全部激酶关系已知。
- `gene_source=ortholog` 的边不继承 SenNet 与文献等级（人类肺共表达与人工资讯不适用于非人类同源蛋白），其余语境字段照常。
- 来源库里的 `AUTOCATALYSIS` 等非激酶写法不入边（本层剔除 {summary['pseudo_kinase_edges_dropped']:,} 条来源记录）。
- 离图模型边（`offgraph_*`）产出但未接入本层，见 `evaluation_report.md`。
"""
    path.write_text(base + '\n\n' + text, encoding='utf-8')


def main() -> None:
    setup_log()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sites = load_sites()
    rel, raw_map = observed_relations(sites)

    edges = pd.DataFrame([{'kinase': k, 'site': s, 'known_sources': ';'.join(sorted(v))}
                          for (k, s), v in rel.items()])
    edges['kinase_raw'] = [';'.join(sorted(raw_map.get((k, s), {k}))) for k, s in zip(edges['kinase'], edges['site'])]
    edges = edges.merge(sites[['site_key', 'uniprot', 'position', 'residue', 'epsd_id', 'substrate_gene',
                               'sources', 'tier', 'in_old_graph', 'n_kinase_labels']],
                        left_on='site', right_on='site_key', how='left')
    edges = edges.rename(columns={'epsd_id': 'substrate_epsd', 'sources': 'site_sources', 'tier': 'site_tier'})
    edges['edge_source'] = 'observed'
    edges['position'] = pd.to_numeric(edges['position'], errors='coerce').astype('Int64')

    model_kinases = set()
    for chunk in pd.read_csv(PROJECT_ROOT / 'prediction/kinase_substrate_predictions.csv', usecols=['kinase'],
                             chunksize=1_000_000):
        model_kinases.update(chunk['kinase'].unique())
    edges['in_model_library'] = edges['kinase'].isin(model_kinases)

    core = pd.read_csv(CORE_EDGES, dtype={'site': str}, usecols=['kinase', 'site', 'probability'])
    core = core.rename(columns={'probability': 'core_probability'})
    edges = edges.merge(core, on=['kinase', 'site'], how='left')
    edges['in_core_network'] = edges['core_probability'].notna()

    core_sites = set(zip(edges['kinase'], edges['substrate_epsd'], edges['position']))
    edges = edges.merge(gtex_evidence(core_sites), on=['kinase', 'substrate_epsd', 'position'], how='left')
    edges = edges.merge(geo_evidence(), on=['kinase', 'site'], how='left')
    edges = edges.merge(sennet_evidence(), on=['kinase', 'substrate_gene'], how='left')
    edges['lit_grade'] = edges['lit_grade'].fillna('').replace('na', '')

    gene = bsn.epsd_gene_map().rename(columns={'substrate_gene': 'gene_symbol'})
    edges = edges.drop(columns=['substrate_gene']).merge(gene, on='substrate_epsd', how='left')
    edges['gene_is_ortholog'] = edges['gene_is_ortholog'].fillna(False)
    edges = edges.rename(columns={'gene_symbol': 'substrate_gene'})
    ortho = edges['gene_is_ortholog'].astype(bool)
    for c in ('sennet_r', 'sennet_r_adj', 'sennet_sup', 'sennet_n'):
        if c in edges.columns:
            edges.loc[ortho, c] = np.nan
    edges.loc[ortho, 'lit_grade'] = ''
    edges = edges.sort_values(['site', 'kinase']).reset_index(drop=True)

    cols = ['kinase', 'kinase_raw', 'in_model_library', 'substrate_epsd', 'substrate_gene', 'gene_source', 'gene_is_ortholog',
            'position', 'residue', 'site', 'site_tier', 'in_old_graph', 'edge_source', 'known_sources',
            'n_kinase_labels', 'in_core_network', 'core_probability', 'site_sources',
            'gtex_n_tissue', 'gtex_r_median', 'gtex_n_sig', 'gtex_r_max_abs', 'gtex_max_tissue',
            'geo_n_supported', 'geo_n_supported_tissue', 'geo_consistency', 'geo_total_score',
            'geo_in_aging_core', 'sennet_r', 'sennet_r_adj', 'sennet_sup', 'sennet_n', 'lit_grade']
    edges = edges[[c for c in cols if c in edges.columns]]
    edges.to_csv(OUT_DIR / 'extension_edges.csv.gz', index=False, compression='gzip')

    n_kin = edges.groupby('site').size().rename('n_known_kinases')
    sites_out = sites.merge(n_kin, left_on='site_key', right_index=True, how='left')
    sites_out['n_known_kinases'] = sites_out['n_known_kinases'].fillna(0).astype(int)
    sites_out['in_extension_edges'] = sites_out['n_known_kinases'].gt(0)
    site_cols = ['site_key', 'uniprot', 'position', 'residue', 'epsd_id', 'substrate_gene', 'tier',
                 'in_old_graph', 'sources', 'has_uniprot_modres', 'has_psp', 'has_epsd', 'has_kinoplex',
                 'has_afk', 'has_kinase_label', 'n_kinase_labels', 'n_known_kinases', 'in_extension_edges',
                 'has_protein_feature']
    sites_out[[c for c in site_cols if c in sites_out.columns]].to_csv(
        OUT_DIR / 'extension_sites.csv.gz', index=False, compression='gzip')

    summary = {
        'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'layer': 'extension (observed sites + known relations + external evidence)',
        'includes_offgraph_edges': False,
        'n_sites': int(len(sites_out)),
        'n_sites_by_tier': sites_out['tier'].value_counts().to_dict(),
        'n_sites_residue': sites_out['residue'].value_counts().to_dict(),
        'n_sites_with_known_kinase': int(sites_out['in_extension_edges'].sum()),
        'n_edges': int(len(edges)),
        'n_kinases': int(edges['kinase'].nunique()),
        'n_kinases_in_model_library': int(edges.loc[edges['in_model_library'], 'kinase'].nunique()),
        'n_edges_residue': edges['residue'].value_counts().to_dict(),
        'n_edges_in_core_network': int(edges['in_core_network'].sum()),
        'known_sources_split': {
            'PSP': int(edges['known_sources'].str.contains('PSP').sum()),
            'EPSD': int(edges['known_sources'].str.contains('EPSD').sum()),
            'UniProt': int(edges['known_sources'].str.contains('UniProt').sum()),
        },
        'site_with_kinoplex_edges': int(edges['site_sources'].str.contains('KinoPlex', na=False).sum()),
        'site_with_afk_edges': int(edges['site_sources'].str.contains('AFK', na=False).sum()),
        'gene_source_counts': edges['gene_source'].fillna('').replace('', 'unmapped').value_counts().to_dict(),
        'ortholog_gene_edges': int(edges['gene_is_ortholog'].sum()),
        'lit_grade_counts': edges['lit_grade'].value_counts().to_dict(),
        'pseudo_kinase_edges_dropped': PSEUDO_KINASES_DROPPED[0],
        'gtex_edge_coverage': round(float(edges['gtex_n_tissue'].notna().mean()), 4),
        'geo_edge_coverage': round(float(edges['geo_total_score'].notna().mean()), 4),
        'sennet_edge_coverage': round(float(edges['sennet_n'].notna().mean()), 4),
    }
    (OUT_DIR / 'extension_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                    encoding='utf-8')
    update_dictionary(summary)
    log.info(f"扩展层边 {len(edges):,}（激酶 {summary['n_kinases']}，位点 {len(sites_out):,}）；"
             f"其中落在核心网络 {summary['n_edges_in_core_network']:,}")
    log.info(f"输出 {OUT_DIR}；日志 {LOG_PATH}")


if __name__ == '__main__':
    main()
