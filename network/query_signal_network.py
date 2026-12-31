#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
查询信号网络：按激酶、底物、位点、残基、来源、文献等级和组织证据筛选子网。

core 层读 core_edges.csv.gz 与 gtex_site_tissue.csv.gz；extension 层读
extension_edges.csv.gz（观测位点 + 已知关系 + 外部证据，不含离图模型边）。
不重新计算分数；组织过滤只取已算好的 GTEx r。
用法示例：
  python3 network/query_signal_network.py --kinase LATS2 --top 20
  python3 network/query_signal_network.py --residue Y --min-prob 0.9 --lit A,D
  python3 network/query_signal_network.py --substrate CDKN1A --tissue brain --min-abs-r 0.4
  python3 network/query_signal_network.py --layer extension --kinase AKT1 --tissue muscle --min-abs-r 0.3
  python3 network/query_signal_network.py --layer extension --kinoplex-only --out network/results/subset.csv
"""

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / 'network/results'
EDGES_PATH = RESULTS / 'core_edges.csv.gz'
EXT_EDGES_PATH = RESULTS / 'extension_edges.csv.gz'
GTEX_TISSUE_PATH = RESULTS / 'gtex_site_tissue.csv.gz'

SHOW_COLS = ['kinase', 'substrate_gene', 'site', 'residue', 'probability', 'core_probability',
             'in_core_network', 'lit_grade', 'is_known', 'known_sources', 'site_tier', 'in_old_graph',
             'gtex_r_median', 'gtex_max_tissue', 'gtex_r_max_abs', 'geo_n_supported_tissue']


def load_edges(layer: str) -> pd.DataFrame:
    path = EXT_EDGES_PATH if layer == 'extension' else EDGES_PATH
    if not path.exists():
        hint = 'build_extension_layer.py' if layer == 'extension' else 'build_signal_network.py'
        raise FileNotFoundError(f'缺少 {path}；先运行 python3 network/{hint}')
    dtype = {'lit_grade': str, 'known_sources': str, 'gene_source': str, 'site': str,
             'residue': str, 'site_tier': str}
    return pd.read_csv(path, dtype=dtype, low_memory=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--layer', choices=['core', 'extension'], default='core')
    ap.add_argument('--kinase', help='激酶名，多个用逗号分隔')
    ap.add_argument('--substrate', help='底物基因符号或 EPSD ID，多个用逗号分隔')
    ap.add_argument('--site', help='位点键，如 EP0014421_S146')
    ap.add_argument('--residue', help='S/T/Y，多个用逗号分隔')
    ap.add_argument('--min-prob', type=float, default=None,
                    help='core 层用 probability，extension 层用 core_probability')
    ap.add_argument('--max-prob', type=float, default=None)
    ap.add_argument('--lit', help='文献等级，多个用逗号分隔，如 A,B；传 none 只保留无等级')
    ap.add_argument('--known-only', action='store_true')
    ap.add_argument('--human-only', action='store_true')
    ap.add_argument('--tier', help='位点层级 A/B（仅 extension 层）')
    ap.add_argument('--kinoplex-only', action='store_true', help='仅保留位点来源含 KinoPlex 的边')
    ap.add_argument('--tissue', help='按 GTEx 组织过滤，需配合 --min-abs-r')
    ap.add_argument('--min-abs-r', type=float, default=None)
    ap.add_argument('--min-gtex-median', type=float, default=None)
    ap.add_argument('--sort-by', default=None)
    ap.add_argument('--top', type=int, default=30, help='控制台展示行数，0 表示全部')
    ap.add_argument('--out', help='导出子集到该 CSV 路径')
    args = ap.parse_args()

    df = load_edges(args.layer)
    prob_col = 'probability' if 'probability' in df.columns else 'core_probability'
    sort_by = args.sort_by or prob_col

    def multi(arg):
        return [x.strip() for x in arg.split(',') if x.strip()]

    if args.kinase:
        df = df[df['kinase'].str.upper().isin([k.upper() for k in multi(args.kinase)])]
    if args.substrate:
        keys = multi(args.substrate)
        df = df[df['substrate_gene'].str.upper().isin([k.upper() for k in keys])
                | df['substrate_epsd'].isin(keys)]
    if args.site:
        df = df[df['site'].isin(multi(args.site))]
    if args.residue:
        df = df[df['residue'].isin([r.upper() for r in multi(args.residue)])]
    if args.min_prob is not None and prob_col in df.columns:
        df = df[df[prob_col].fillna(-1) >= args.min_prob]
    if args.max_prob is not None and prob_col in df.columns:
        df = df[df[prob_col].fillna(-1) <= args.max_prob]
    if args.lit:
        grades = multi(args.lit)
        if 'none' in [g.lower() for g in grades]:
            df = df[df['lit_grade'].fillna('') == '']
        else:
            df = df[df['lit_grade'].isin([g.upper() for g in grades])]
    if args.known_only and 'is_known' in df.columns:
        df = df[df['is_known']]
    if args.human_only:
        if 'human_gene_mapped' in df.columns:
            df = df[df['human_gene_mapped']]
        else:
            df = df[df['gene_source'].isin(['epsd_map', 'hgnc'])]
    if args.tier:
        if 'site_tier' not in df.columns:
            raise SystemExit('--tier 仅用于 extension 层')
        df = df[df['site_tier'].isin([t.upper() for t in multi(args.tier)])]
    if args.kinoplex_only:
        if 'site_sources' not in df.columns:
            raise SystemExit('--kinoplex-only 仅用于 extension 层')
        df = df[df['site_sources'].str.contains('KinoPlex', na=False)]

    if args.tissue:
        if args.layer == 'extension':
            df = df[df['gtex_max_tissue'].fillna('').str.lower().str.contains(args.tissue.lower())]
            if args.min_abs_r is not None:
                df = df[df['gtex_r_max_abs'].abs() >= args.min_abs_r]
            if df.empty:
                raise SystemExit(f'GTEx 组织无匹配：{args.tissue}')
        else:
            g = pd.read_csv(GTEX_TISSUE_PATH)
            names = set(g['tissue'].unique())
            if args.tissue in names:
                sel, label = g['tissue'] == args.tissue, args.tissue
            else:
                sel, label = g['tissue'].str.lower().str.contains(args.tissue.lower()), args.tissue
            g = g[sel]
            if g.empty:
                raise SystemExit(f'GTEx 组织无匹配：{args.tissue}；可选示例 {sorted(names)[:5]} …')
            agg = g.groupby(['kinase', 'site']).agg(**{
                f'gtex_r::{label}': ('correlation', 'median'),
                f'gtex_n_tissue::{label}': ('correlation', 'size'),
            }).reset_index()
            df = df.merge(agg, on=['kinase', 'site'], how='inner')
            if args.min_abs_r is not None:
                df = df[df[f'gtex_r::{label}'].abs() >= args.min_abs_r]

    if args.min_gtex_median is not None:
        df = df[df['gtex_r_median'] >= args.min_gtex_median]

    if sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=False)

    print(f'层 {args.layer}；子网边数 {len(df):,}；激酶 {df["kinase"].nunique()}；位点 {df["site"].nunique()}')
    if len(df):
        show = df[[c for c in SHOW_COLS if c in df.columns]].head(args.top if args.top > 0 else len(df))
        print(show.to_string(index=False))

    if args.out:
        out = Path(args.out)
        if not out.is_absolute():
            out = PROJECT_ROOT / out
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        print(f'已导出 {len(df):,} 行到 {out}')


if __name__ == '__main__':
    main()
