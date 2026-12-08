#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用 Kinase Library 的逐激酶 PSSM 给图内全部 S/T 位点打分，构建"激酶×位点"先验矩阵，
供训练脚本作为 KL motif 先验注入（model.kl_profile，kl_gate 软开关，见 docs/kinase_library_plan.md）。

输入:
  --pssm-csv    origin_data/kinase_library/pssm_scaled.csv（extract_kl_pssm.py 产出）
  --kinase-map  origin_data/kinase_library_kinase_map.csv（kl_name -> 图节点名；model 空 = 丢弃）
  --graph       带 window 的异构图 .pt
  --out         输出 npy [num_kinase, num_site] float32

打分与官方 kinase-library 包（TheKinaseLibrary/kinase-library）一致:
  位置 -5..-1、+1..+4（ser_thr_pos），31-mer 窗口中心不计入乘积，
  log2 分数 = Σ_{9 位置} log2(M[位置, 残基]) + log2(S0|T0)，即线性分数 = ∏ M × (S0|T0)；
  窗口编码 0（缺失/非标准残基）的位置按官方做法跳过（该位置不贡献）；
  中心不是 S/T 的位点不打分。
百分位参照系 = 图内全部可打分的 S/T 位点（同一参照集对每个激酶排序），
输出中心化百分位 pct/100 - 0.5：未映射激酶（含家族节点）、Y 位点、无窗口位点均为 0，
训练时 gate×0 不贡献，无需 mask。输出与运行环境无关（无随机性、只依赖图与 CSV）。

用法:
    python3 data_prep/build_kl_profile.py \
        --pssm-csv origin_data/kinase_library/pssm_scaled.csv \
        --kinase-map origin_data/kinase_library_kinase_map.csv \
        --graph origin_data/joint_hetero_graph_motif.pt \
        --out origin_data/kinase_library_scores.npy
"""

import argparse
import logging

import numpy as np
import pandas as pd
import torch

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# 窗口编码与 data_prep/add_motif_features.py 一致: 0 = 填充/非标准残基, 1..20 = 下表
AA_ORDER = 'ACDEFGHIKLMNPQRSTVWY'
CODE_S, CODE_T = AA_ORDER.index('S') + 1, AA_ORDER.index('T') + 1     # 16, 17
KL_POS = [(-5, -5), (-4, -4), (-3, -3), (-2, -2), (-1, -1),
          (1, 1), (2, 2), (3, 3), (4, 4)]                             # (PSSM 列名偏移, 相对中心的窗口偏移)


def load_kinase_map(path):
    """kinase 映射表 -> {kl_name: 图节点名}；model 为空的条目丢弃。返回 (映射, 丢弃名单)。"""
    kdf = pd.read_csv(path)
    mapping = {str(k): str(m) for k, m in zip(kdf['kl_name'], kdf['model']) if pd.notna(m) and str(m)}
    dropped = [str(k) for k, m in zip(kdf['kl_name'], kdf['model']) if pd.isna(m)]
    return mapping, dropped


def load_pssm(path):
    """PSSM CSV -> (激酶名列表, log2M 数组 [n_kinase, 9, 21] 按窗口编码索引, log2(S0), log2(T0))。

    log2M[k, j, c]（c = 1..20）= log2(M[kl, "位置偏移 + AA_ORDER[c-1]"])；c = 0 恒为 0（缺失位置不贡献）。"""
    df = pd.read_csv(path)
    kinases = df['kinase'].tolist()
    n = len(kinases)
    log2m = np.zeros((n, len(KL_POS), len(AA_ORDER) + 1), dtype=np.float64)
    for i, kl in enumerate(kinases):
        row = df[df['kinase'] == kl].iloc[0]
        for j, (col_off, _) in enumerate(KL_POS):
            for c in range(1, len(AA_ORDER) + 1):
                val = row[f'{col_off}{AA_ORDER[c - 1]}']
                if pd.notna(val) and float(val) > 0:
                    log2m[i, j, c] = np.log2(float(val))
    with np.errstate(divide='ignore'):
        log_s0 = np.log2(df['S0'].where(df['S0'] > 0).to_numpy(dtype=float))
        log_t0 = np.log2(df['T0'].where(df['T0'] > 0).to_numpy(dtype=float))
    bad = int(np.isnan(log_s0).sum() + np.isnan(log_t0).sum())
    if bad:
        logging.warning(f"{bad} 个激酶的 S0/T0 非正，其打分按缺失处理（行置 0）")
    return kinases, log2m, log_s0, log_t0


def score_sites(log2m_k, log_fav_center, window_codes, codes_valid):
    """一个激酶对全部可打分位点的 log2 分数。

    log2m_k: [9, 21]；log_fav_center: [n_site] 中心 S/T 偏好项（log2 S0 或 log2 T0）；
    window_codes: [n_site, 9] 窗口编码；codes_valid: [n_site, 9] 编码是否有效（>0）。"""
    total = log_fav_center.copy()
    for j in range(window_codes.shape[1]):
        contrib = np.where(codes_valid[:, j], log2m_k[j, window_codes[:, j]], 0.0)
        total = total + contrib
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pssm-csv', required=True, help='extract_kl_pssm.py 产出的 PSSM CSV')
    parser.add_argument('--kinase-map', required=True, help='KL 激酶名 -> 图节点名映射表')
    parser.add_argument('--graph', required=True, help='带 window 的异构图 .pt')
    parser.add_argument('--out', required=True, help='输出 npy 路径')
    args = parser.parse_args()

    data = torch.load(args.graph, map_location='cpu', weights_only=False)
    kinase_names = list(data['kinase'].node_names)
    site_names = list(data['site'].node_names)
    num_kinase, num_site = len(kinase_names), len(site_names)
    windows = data['site'].window.cpu().numpy().astype(np.int64)
    center_col = windows.shape[1] // 2
    logging.info(f"图: 激酶 {num_kinase} | 位点 {num_site} | 窗口长 {windows.shape[1]}")

    # 1. 可打分位点: 中心为 S/T
    center = windows[:, center_col]
    scorable = np.where((center == CODE_S) | (center == CODE_T))[0]
    center_s = center[scorable] == CODE_S
    n_missing_center = num_site - len(scorable)
    logging.info(f"可打分位点: {len(scorable)}（Y 中心 {int((center == AA_ORDER.index('Y') + 1).sum())} 个、"
                 f"无窗口/非标准中心 {n_missing_center - int((center == AA_ORDER.index('Y') + 1).sum())} 个不打分）")

    # 2. 9 个 PSSM 位置的窗口编码
    window_codes = windows[np.ix_(scorable, [center_col + off for _, off in KL_POS])]
    codes_valid = window_codes > 0
    n_partial = int((~codes_valid.all(axis=1)).sum())
    if n_partial:
        logging.info(f"{n_partial} 个位点的 9 位置里有缺失（按官方做法跳过该位置）")

    # 3. PSSM 与激酶映射
    kl_kinases, log2m, log_s0, log_t0 = load_pssm(args.pssm_csv)
    mapping, dropped = load_kinase_map(args.kinase_map)
    logging.info(f"PSSM: {len(kl_kinases)} 个激酶 | 映射表 {len(mapping)} 条（丢弃 {len(dropped)}）: {dropped}")
    node_to_idx = {n: i for i, n in enumerate(kinase_names)}
    used = {}                                   # 图节点名 -> kl_name（重名冲突检查）
    for kl, node in mapping.items():
        if node not in node_to_idx:
            logging.warning(f"映射目标不在图里: {kl} -> {node}")
            continue
        if node in used:
            logging.warning(f"两个 KL 名映射到同一节点 {node}: {used[node]} 与 {kl}，仅保留 {used[node]}")
            continue
        used[node] = kl
    if kl_kinases != sorted(kl_kinases, key=str):
        pass
    kl_row = {kl: i for i, kl in enumerate(kl_kinases)}

    # 4. 逐激酶打分 + 激酶内百分位（参照系 = 全部可打分位点）
    profile = np.zeros((num_kinase, num_site), dtype=np.float32)
    n_used, log_fav_missing = 0, 0
    for node, kl in sorted(used.items(), key=lambda x: node_to_idx[x[0]]):
        k = kl_row.get(kl)
        if k is None:
            logging.warning(f"PSSM 里没有 {kl}，跳过 {node}")
            continue
        if np.isnan(log_s0[k]) or np.isnan(log_t0[k]):
            log_fav_missing += 1
            continue
        log_fav_center = np.where(center_s, log_s0[k], log_t0[k])
        scores = score_sites(log2m[k], log_fav_center, window_codes, codes_valid)
        order = np.argsort(scores, kind='stable')
        pct = np.searchsorted(scores[order], scores, side='right') / len(scores)
        profile[node_to_idx[node], scorable] = (pct - 0.5).astype(np.float32)
        n_used += 1
    logging.info(f"完成打分: {n_used} 个图节点有 KL 行"
                  + (f"（{log_fav_missing} 个因 S0/T0 非正跳过）" if log_fav_missing else ""))

    # 5. 落盘与统计
    np.save(args.out, profile)
    covered_sites = profile != 0
    logging.info(f"输出 {args.out}: 形状 {profile.shape}，非零 {int(covered_sites.sum())} 项"
                 f"（{int(covered_sites.any(axis=0).sum())}/{num_site} 个位点被至少一个激酶覆盖）")
    fam = sum(1 for n in kinase_names if str(n).startswith('FAMILY_'))
    logging.info(f"图内实激酶 {num_kinase - fam} 个，KL 覆盖 {n_used} 个 | 参照位点集 {len(scorable)} 个")


if __name__ == '__main__':
    main()
