#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
由 KinoPlex STY 结构 atlas 构造位点级结构可及性先验。

输入：origin_data/kinoplex/Complete_KinoPlex_STY_Structural_Atlas.feather（download_kinoplex.py 下载）
      origin_data/joint_hetero_graph_motif.pt（图，取位点节点名与窗口）
      origin_data/mapping_epsd_to_gene.csv（EPSD → UniProt 反查）
输出：origin_data/kinoplex_site_map.csv（位点节点 / uniprot / residue_number / hit）
      origin_data/kinoplex_accessibility.npy [n_sites] float32
用法（WSL 项目根目录）：python3 data_prep/build_struct_prior.py
"""

import os
import re

import numpy as np
import pandas as pd
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ATLAS = os.path.join(ROOT, 'origin_data/kinoplex/Complete_KinoPlex_STY_Structural_Atlas.feather')
GRAPH = os.path.join(ROOT, 'origin_data/joint_hetero_graph_motif.pt')
SITE_MERS = os.path.join(ROOT, 'origin_data/kinoplex/site_mers.npz')
E2G = os.path.join(ROOT, 'origin_data/mapping_epsd_to_gene.csv')
SITE_MAP_OUT = os.path.join(ROOT, 'origin_data/kinoplex_site_map.csv')
PRIOR_OUT = os.path.join(ROOT, 'origin_data/kinoplex_accessibility.npy')

FEATS = ['SASA_Ratio', 'relative_sasa', 'disorder_score', 'AvgDepth', 'normalized_packing']
FLIP = {'AvgDepth': True, 'normalized_packing': True}
ALPHA = 'ACDEFGHIKLMNPQRSTVWY'


def load_graph_sites():
    if os.path.exists(SITE_MERS):
        z = np.load(SITE_MERS)
        return [str(s) for s in z['sites']], [str(m) for m in z['mers']]
    data = torch.load(GRAPH, weights_only=False)
    sites = [str(s) for s in data['site'].node_names]
    mers = []
    for row in data['site'].window:
        letters = ''.join(ALPHA[int(x) - 1] if 1 <= int(x) <= 20 else '_'
                          for x in row.tolist())
        mers.append(letters[8:23])
    return sites, mers


def main():
    sites, mers = load_graph_sites()
    epsd2acc = {}
    e2g = pd.read_csv(E2G, dtype=str)
    for r in e2g.itertuples(index=False):
        epsd2acc.setdefault(str(r.epsd_id).strip(), set()).add(str(r.uniprot_id).strip().upper())

    atlas = pd.read_feather(ATLAS, columns=['UniProtID', 'ResidueNumber', 'ResidueType',
                                            'Motif'] + FEATS)
    for f in FEATS:
        atlas[f] = pd.to_numeric(atlas[f], errors='coerce')
    atlas['acc'] = atlas['UniProtID'].astype(str).str.strip().str.upper()
    atlas['resnum'] = atlas['ResidueNumber'].astype(int)
    atlas['aa'] = atlas['ResidueType'].astype(str).str.upper().str[0]
    atlas['mer'] = atlas['Motif'].astype(str).str.upper()

    stat = {}
    for f in FEATS:
        mu, sd = atlas[f].mean(), atlas[f].std()
        if np.isfinite(sd) and sd > 0:
            stat[f] = (mu, sd)
    atlas['score'] = 0.0
    for f, (mu, sd) in stat.items():
        atlas['score'] = atlas['score'] + (-1.0 if FLIP.get(f) else 1.0) * (atlas[f] - mu) / sd
    atlas['score'] = atlas['score'] / max(len(stat), 1)
    print(f'参与合成的特征 {sorted(stat)}，零方差跳过 {sorted(set(FEATS) - set(stat))}')

    by_key = {}
    for r in atlas.itertuples(index=False):
        by_key.setdefault((r.acc, r.resnum), []).append(r)

    def mer_ok(src, ref):
        pairs = [(a, b) for a, b in zip(src, ref) if a in ALPHA and b in ALPHA]
        return all(a == b for a, b in pairs) if pairs else True

    rows, pri = [], np.full(len(sites), np.nan)
    n_hit = n_multi = 0
    for i, (site, mer) in enumerate(zip(sites, mers)):
        epsd, rest = site.split('_', 1)
        m = re.match(r'([STY])(\d+)$', rest)
        rec = dict(site=site, uniprot='', residue_number='', hit=0)
        if m:
            pos, aa = int(m.group(2)), m.group(1)
            cand = [r for acc in epsd2acc.get(epsd, ())
                    for r in by_key.get((acc, pos), ())]
            agree = [r for r in cand if r.aa == aa and mer_ok(r.mer, mer)]
            picked = agree or cand
            if picked:
                rec.update(uniprot=picked[0].acc, residue_number=pos, hit=1)
                pri[i] = float(np.nanmean([r.score for r in picked]))
                n_hit += 1
                if len(picked) > 1:
                    n_multi += 1
        rows.append(rec)

    vals = pri[~np.isnan(pri)]
    pri = np.where(np.isnan(pri), vals.mean(), pri)
    np.save(PRIOR_OUT, pri.astype(np.float32))
    pd.DataFrame(rows).to_csv(SITE_MAP_OUT, index=False)
    print(f'位点 {len(sites)}，命中 {n_hit}，多候选取均值 {n_multi}')
    print(f'先验已保存: {PRIOR_OUT}，映射表: {SITE_MAP_OUT}')


if __name__ == '__main__':
    main()
