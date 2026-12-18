#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
按 KinoPlex 论文规则（docs/kinoplex_plan.md）生成激酶归属对：
位点结构可磷酸化（MOESM5 FDR≤0.05）且 PSSM 分数 ≥ 该激酶全蛋白组 S/T 背景的 99 百分位。

输入：origin_data/kinoplex/Complete_KinoPlex_STY_Structural_Atlas.feather
      origin_data/kinoplex/phosphocompetent_ST.csv
      origin_data/kinoplex/site_mers.npz
      origin_data/kinoplex_site_map.csv
      origin_data/kinase_library/pssm_scaled.csv
      origin_data/kinase_library_kinase_map.csv
输出：origin_data/kinoplex_assign_pairs.csv（kinase / site）
      origin_data/kinoplex_pool_sites.csv（site）
用法（WSL 项目根目录，conda 解释器）：~/miniconda3/bin/python data_prep/build_kinoplex_assign.py
打分语义与 data_prep/build_kl_profile.py 一致（官方 kinase-library 包：9 位置 log2 求和 + S0/T0 中心项，缺失位置跳过）。
"""

import os
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ATLAS = os.path.join(ROOT, 'origin_data/kinoplex/Complete_KinoPlex_STY_Structural_Atlas.feather')
COMPETENT = os.path.join(ROOT, 'origin_data/kinoplex/phosphocompetent_ST.csv')
SITE_MERS = os.path.join(ROOT, 'origin_data/kinoplex/site_mers.npz')
SITE_MAP = os.path.join(ROOT, 'origin_data/kinoplex_site_map.csv')
PSSM_CSV = os.path.join(ROOT, 'origin_data/kinase_library/pssm_scaled.csv')
KINASE_MAP = os.path.join(ROOT, 'origin_data/kinase_library_kinase_map.csv')
PAIRS_OUT = os.path.join(ROOT, 'origin_data/kinoplex_assign_pairs.csv')
POOL_OUT = os.path.join(ROOT, 'origin_data/kinoplex_pool_sites.csv')

AA_ORDER = 'ACDEFGHIKLMNPQRSTVWY'
AA_CODE = {aa: i + 1 for i, aa in enumerate(AA_ORDER)}
KL_POS = [2, 3, 4, 5, 6, 8, 9, 10, 11]
PERCENTILE = 99.0


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_pssm(path):
    df = pd.read_csv(path)
    kinases = df['kinase'].tolist()
    log2m = np.zeros((len(kinases), len(KL_POS), len(AA_ORDER) + 1), dtype=np.float64)
    for i in range(len(kinases)):
        row = df.iloc[i]
        for j, col_idx in enumerate(KL_POS):
            off = col_idx - 7
            for c in range(1, len(AA_ORDER) + 1):
                val = row[f'{off}{AA_ORDER[c - 1]}']
                if pd.notna(val) and float(val) > 0:
                    log2m[i, j, c] = np.log2(float(val))
    with np.errstate(divide='ignore'):
        log_s0 = np.log2(df['S0'].where(df['S0'] > 0).to_numpy(dtype=float))
        log_t0 = np.log2(df['T0'].where(df['T0'] > 0).to_numpy(dtype=float))
    return kinases, log2m, log_s0, log_t0


def encode(mers):
    codes = np.zeros((len(mers), 15), dtype=np.uint8)
    for i, m in enumerate(mers):
        for j, ch in enumerate(str(m)[:15]):
            codes[i, j] = AA_CODE.get(ch, 0)
    window = codes[:, KL_POS]
    return window, window > 0


def score(log2m_k, log_fav_center, window, valid):
    total = log_fav_center.copy()
    for j in range(window.shape[1]):
        total = total + np.where(valid[:, j], log2m_k[j, window[:, j]], 0.0)
    return total


def main():
    t0 = time.time()
    atlas = pd.read_feather(ATLAS, columns=['ResidueType', 'Motif'])
    st = atlas[atlas['ResidueType'].astype(str).str.upper().str[0].isin(['S', 'T'])]
    bg_mers = st['Motif'].astype(str).str.upper().to_numpy()
    bg_center_s = st['ResidueType'].astype(str).str.upper().str[0].to_numpy() == 'S'
    bg_window, bg_valid = encode(bg_mers)
    log(f'背景集 S/T 位点 {len(bg_mers)}（atlas 全部位点 {len(atlas)}）')

    competent = set(pd.read_csv(COMPETENT)['site'].astype(str))
    sm = pd.read_csv(SITE_MAP, dtype=str)
    sm = sm[(sm['hit'] == '1') & sm['uniprot'].notna()]
    sm['key'] = sm['uniprot'] + '_' + sm['residue_number']
    sm['res'] = sm['site'].str.extract(r'_([STY])(\d+)$')[0]
    sm = sm[sm['res'].isin(['S', 'T']) & sm['key'].isin(competent)]
    log(f'候选池: 可磷酸化键 {len(competent)}，图位点命中 {len(sm)}')

    z = np.load(SITE_MERS, allow_pickle=True)
    mer_of = dict(zip((str(s) for s in z['sites']), (str(m) for m in z['mers'])))
    pool_mers = [mer_of[s] for s in sm['site']]
    pool_center_s = (sm['res'].to_numpy() == 'S')
    pool_window, pool_valid = encode(pool_mers)

    kinases, log2m, log_s0, log_t0 = load_pssm(PSSM_CSV)
    kdf = pd.read_csv(KINASE_MAP)
    mapping = {str(k): str(m) for k, m in zip(kdf['kl_name'], kdf['model'])
               if pd.notna(m) and str(m)}
    kl_row = {k: i for i, k in enumerate(kinases)}
    log(f'激酶映射 {len(mapping)} 条（表 {len(kdf)} 行）')

    pairs = []
    thresholds = []
    n_used = 0
    for kl, node in sorted(mapping.items(), key=lambda x: x[1]):
        k = kl_row.get(kl)
        if k is None:
            continue
        if np.isnan(log_s0[k]) or np.isnan(log_t0[k]):
            continue
        bg_scores = score(log2m[k], np.where(bg_center_s, log_s0[k], log_t0[k]),
                           bg_window, bg_valid)
        thr = np.percentile(bg_scores, PERCENTILE)
        pool_scores = score(log2m[k], np.where(pool_center_s, log_s0[k], log_t0[k]),
                            pool_window, pool_valid)
        assigned = sm['site'].to_numpy()[pool_scores >= thr]
        n_used += 1
        thresholds.append(float(thr))
        pairs.extend((node, s) for s in assigned)

    pairs_df = pd.DataFrame(pairs, columns=['kinase', 'site'])
    pool_df = pd.DataFrame({'site': sm['site'].to_numpy()})
    pairs_df.to_csv(PAIRS_OUT, index=False)
    pool_df.to_csv(POOL_OUT, index=False)
    per_k = pairs_df.groupby('kinase').size()
    log(f'激酶 {n_used} 个，99 百分位阈值中位 {np.median(thresholds):.2f}、'
        f'范围 [{min(thresholds):.2f}, {max(thresholds):.2f}]（log2 分数）')
    log(f'归属对 {len(pairs_df)}，逐激酶归属数中位 {per_k.median():.0f}、'
        f'范围 [{per_k.min()}, {per_k.max()}]')
    log(f'输出: {PAIRS_OUT}，{POOL_OUT}，耗时 {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
