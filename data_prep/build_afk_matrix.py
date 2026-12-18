#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""将 AFK 人类预测 CSV 转为图位点 × 图激酶的半稠密分数矩阵。

输入：origin_data/afk/ 两个官方 CSV、origin_data/kinoplex_site_map.csv、
      origin_data/hgnc_complete_set.txt、origin_data/kinase_alias_map.csv。
输出：origin_data/afk_scores.npz、origin_data/afk_site_map.csv。
用法（WSL 项目根目录）：~/miniconda3/bin/python data_prep/build_afk_matrix.py
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / 'origin_data/afk'
SCORE_CSV = RAW_DIR / 'afk_phosphosite_kinase_prediction_score.csv'
META_CSV = RAW_DIR / 'afk_predicted_kinase_metadata.csv'
SITE_MAP = ROOT / 'origin_data/kinoplex_site_map.csv'
HGNC = ROOT / 'origin_data/hgnc_complete_set.txt'
ALIAS = ROOT / 'origin_data/kinase_alias_map.csv'
OUT_NPZ = ROOT / 'origin_data/afk_scores.npz'
OUT_MAP = ROOT / 'origin_data/afk_site_map.csv'


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_sites():
    sm = pd.read_csv(SITE_MAP, dtype=str)
    sm = sm[(sm['hit'] == '1') & sm['uniprot'].notna()].copy()
    parsed = sm['site'].str.extract(r'_([ST])(\d+)$')
    sm = sm[parsed[0].notna()].copy()
    sm['aa'] = parsed.loc[sm.index, 0]
    sm['pos'] = parsed.loc[sm.index, 1].astype(int)
    sm['acc'] = sm['uniprot'].str.strip().str.upper()
    sm = sm.sort_values('site').reset_index(drop=True)
    by_key = {}
    for i, r in enumerate(sm.itertuples(index=False)):
        by_key.setdefault((r.acc, r.pos), []).append(i)
    return sm, by_key


def load_kinases():
    alias = pd.read_csv(ALIAS, dtype=str).fillna('')
    nodes = set(alias.loc[alias['entity_type'] == 'kinase', 'canonical'].str.upper()) - {''}
    sym2node = {}
    for r in alias[alias['entity_type'] == 'kinase'].itertuples(index=False):
        node = r.canonical.strip().upper()
        for value in (r.canonical_sym, r.raw_name):
            key = value.strip().upper()
            if key:
                sym2node.setdefault(key, node)

    hg = pd.read_csv(HGNC, sep='\t', dtype=str, low_memory=False)
    acc2sym = {}
    for r in hg[hg['uniprot_ids'].notna()].itertuples(index=False):
        for acc in str(r.uniprot_ids).split(';'):
            acc2sym.setdefault(acc.strip().upper(), str(r.symbol).strip().upper())

    meta = pd.read_csv(META_CSV, dtype=str)
    records = []
    seen = set()
    for r in meta.itertuples(index=False):
        acc = str(r.kinase_accession).strip().upper()
        sym = acc2sym.get(acc, '')
        node = sym if sym in nodes else sym2node.get(sym, '')
        if not node or node in seen:
            continue
        seen.add(node)
        records.append((acc, node, str(r.kinase_group), str(r.kinase_family)))
    if not records:
        raise RuntimeError('AFK 激酶元数据没有映射到任何图节点')
    return records, len(meta)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--chunk-size', type=int, default=2000)
    ap.add_argument('--input', default=str(SCORE_CSV))
    ap.add_argument('--metadata', default=str(META_CSV))
    args = ap.parse_args()

    sites, by_key = load_sites()
    kinase_records, n_meta = load_kinases()
    accessions = [r[0] for r in kinase_records]
    kinases = [r[1] for r in kinase_records]
    col_of_acc = {acc: j for j, acc in enumerate(accessions)}
    log(f'图内 S/T 位点 {len(sites)}；AFK 激酶映射 {len(kinases)}/{n_meta}')

    n_sites, n_kinases = len(sites), len(kinases)
    scores = np.full((n_sites, n_kinases), np.nan, dtype=np.float32)
    used = np.zeros(n_sites, dtype=bool)
    confidence = np.full(n_sites, np.nan, dtype=np.float32)
    confidence_class = np.full(n_sites, '', dtype=object)
    source_row = np.zeros(n_sites, dtype=np.int64)
    mapped_score_count = np.zeros(n_sites, dtype=np.int32)

    columns = ['substrate_accession', 'unp_residue_number', 'unp_residue_name',
               'kinase_scores', 'site_prediction_confidence', 'confidence_classification']
    n_rows = n_duplicate = 0
    t0 = time.time()
    for chunk in pd.read_csv(args.input, usecols=columns, chunksize=args.chunk_size,
                             dtype={'substrate_accession': str, 'unp_residue_name': str,
                                    'confidence_classification': str}, low_memory=False):
        for r in chunk.itertuples(index=False):
            n_rows += 1
            acc = str(r.substrate_accession).strip().upper()
            try:
                pos = int(r.unp_residue_number)
            except (TypeError, ValueError):
                continue
            candidates = by_key.get((acc, pos), ())
            site_row = next((i for i in candidates if sites.at[i, 'aa'] == str(r.unp_residue_name).upper()), None)
            if site_row is None:
                continue
            if used[site_row]:
                n_duplicate += 1
                continue
            try:
                values = json.loads(r.kinase_scores)
                if not isinstance(values, dict):
                    raise TypeError('kinase_scores 不是 JSON 对象')
            except (TypeError, ValueError, json.JSONDecodeError) as exc:
                raise RuntimeError(f'第 {n_rows} 条数据 kinase_scores 解析失败') from exc
            n_mapped = 0
            for kacc, value in values.items():
                j = col_of_acc.get(str(kacc).strip().upper())
                if j is None:
                    continue
                try:
                    scores[site_row, j] = float(value)
                    n_mapped += 1
                except (TypeError, ValueError):
                    pass
            used[site_row] = True
            confidence[site_row] = pd.to_numeric(r.site_prediction_confidence, errors='coerce')
            confidence_class[site_row] = str(r.confidence_classification)
            source_row[site_row] = n_rows
            mapped_score_count[site_row] = n_mapped
        if n_rows % 50000 < args.chunk_size:
            log(f'已读 {n_rows} 行，定位位点 {int(used.sum())}，耗时 {time.time() - t0:.0f}s')

    keep = np.flatnonzero(used)
    if not len(keep):
        raise RuntimeError('AFK 输入没有定位到任何图位点')
    out_sites = sites.iloc[keep]['site'].to_numpy(dtype=str)
    np.savez_compressed(
        OUT_NPZ,
        scores=scores[keep], sites=out_sites, kinases=np.asarray(kinases, dtype=str),
        kinase_accessions=np.asarray(accessions, dtype=str),
        kinase_groups=np.asarray([r[2] for r in kinase_records], dtype=str),
        kinase_families=np.asarray([r[3] for r in kinase_records], dtype=str),
        site_prediction_confidence=confidence[keep],
        confidence_classification=confidence_class[keep].astype(str),
        source_row=source_row[keep], n_mapped_scores=mapped_score_count[keep],
    )
    site_out = sites.iloc[keep][['site', 'acc', 'pos', 'aa']].rename(
        columns={'acc': 'substrate_accession', 'pos': 'unp_residue_number', 'aa': 'unp_residue_name'})
    site_out['site_prediction_confidence'] = confidence[keep]
    site_out['confidence_classification'] = confidence_class[keep]
    site_out['source_row'] = source_row[keep]
    site_out['n_mapped_scores'] = mapped_score_count[keep]
    site_out.to_csv(OUT_MAP, index=False)
    log(f'读取 {n_rows} 行；输出 {len(keep)} 位点 × {n_kinases} 激酶，重复位点 {n_duplicate}')
    log(f'输出: {OUT_NPZ}，{OUT_MAP}，耗时 {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
