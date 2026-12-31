#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
查询核心信号网络：按激酶、底物、位点、残基、来源、文献等级和组织证据筛选子网。

输入为 network/results/core_edges.csv.gz 与 gtex_site_tissue.csv.gz，
不重新计算分数；组织过滤只取该组织已算好的 GTEx r。
用法示例：
  python3 network/query_signal_network.py --kinase LATS2 --top 20
  python3 network/query_signal_network.py --residue Y --min-prob 0.9 --lit A,D
  python3 network/query_signal_network.py --substrate CDKN1A --tissue brain --min-abs-r 0.4
  python3 network/query_signal_network.py --known-only --out network/results/subset.csv
"""

import argparse
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / 'network/results'
EDGES_PATH = RESULTS / 'core_edges.csv.gz'
GTEX_TISSUE_PATH = RESULTS / 'gtex_site_tissue.csv.gz'

SHOW_COLS = ['kinase', 'substrate_gene', 'site', 'residue', 'probability', 'lit_grade',
             'is_known', 'known_sources', 'gtex_r_median', 'gtex_max_tissue', 'geo_n_supported_tissue']


def load_edges() -> pd.DataFrame:
    if not EDGES_PATH.exists():
        raise FileNotFoundError(f'缺少 {EDGES_PATH}；先运行 python3 network/build_signal_network.py')
    return pd.read_csv(EDGES_PATH, dtype={'lit_grade': str, 'known_sources': str, 'gene_source': str})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--kinase', help='激酶名，多个用逗号分隔')
    ap.add_argument('--substrate', help='底物基因符号或 EPSD ID，多个用逗号分隔')
    ap.add_argument('--site', help='位点键，如 EP0014421_S146')
    ap.add_argument('--residue', help='S/T/Y，多个用逗号分隔')
    ap.add_argument('--min-prob', type=float, default=None)
    ap.add_argument('--max-prob', type=float, default=None)
    ap.add_argument('--lit', help='文献等级，多个用逗号分隔，如 A,B；传 none 只保留无等级')
    ap.add_argument('--known-only', action='store_true')
    ap.add_argument('--human-only', action='store_true')
    ap.add_argument('--tissue', help='按 GTEx 组织过滤，需配合 --min-abs-r')
    ap.add_argument('--min-abs-r', type=float, default=None)
    ap.add_argument('--min-gtex-median', type=float, default=None)
    ap.add_argument('--sort-by', default='probability')
    ap.add_argument('--top', type=int, default=30, help='控制台展示行数，0 表示全部')
    ap.add_argument('--out', help='导出子集到该 CSV 路径')
    args = ap.parse_args()

    df = load_edges()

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
    if args.min_prob is not None:
        df = df[df['probability'] >= args.min_prob]
    if args.max_prob is not None:
        df = df[df['probability'] <= args.max_prob]
    if args.lit:
        grades = multi(args.lit)
        if 'none' in [g.lower() for g in grades]:
            df = df[df['lit_grade'].fillna('') == '']
        else:
            df = df[df['lit_grade'].isin([g.upper() for g in grades])]
    if args.known_only:
        df = df[df['is_known']]
    if args.human_only:
        df = df[df['human_gene_mapped']]

    if args.tissue:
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

    if args.sort_by in df.columns:
        df = df.sort_values(args.sort_by, ascending=False)

    print(f'子网边数 {len(df):,}；激酶 {df["kinase"].nunique()}；位点 {df["site"].nunique()}')
    if len(df):
        show = df[SHOW_COLS].head(args.top if args.top > 0 else len(df))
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
