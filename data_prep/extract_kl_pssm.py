#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 Johnson et al. (Nature 2023, 10.1038/s41586-022-05575-3) 的 Supplementary
Table 2（PSPA 数据与 PSSM）抽取打分矩阵，输出为纯 CSV，供 build_kl_profile.py 使用。

输入 xlsx 的两张表（列布局一致：1 列激酶名 + 9 位置 × 23 残基 = 207 数据列）:
    ser_thr_all_norm_scaled_matrice   打分矩阵 M（位置归一化 × 随机肽概率，1.0 = 中性）
    ser_thr_all_raw_matrices          原始密度矩阵（用于计算 S/T 中心偏好 S0/T0）

S0/T0 计算与官方 kinase-library 包（utils/matrix_processing.compute_st_favorability）
逐式一致:
    s_sum = Σ_raw['S'],  t_sum = Σ_raw['T']        （9 个位置求和）
    s_ctrl = 0.75*s_sum - 0.25*t_sum,  t_ctrl = 0.75*t_sum - 0.25*s_sum
    S0 = s_ctrl / max(s_ctrl, t_ctrl),  T0 = t_ctrl / max(s_ctrl, t_ctrl)
打分时位点得分为 ∏ M[位置, 残基] × (S0|T0)，S0/T0 的这一步就是从这里来的。

输出 CSV 列: kinase, S0, T0, 207 个 "位置+残基" 值（-5P ... 4y），float 保留 6 位。
只需要在有 openpyxl 的环境跑一次；之后 build_kl_profile.py 只读 CSV，不依赖 openpyxl。

用法:
    python3 data_prep/extract_kl_pssm.py \
        --xlsx origin_data/kinase_library/table2_pssm.xlsx \
        --out  origin_data/kinase_library/pssm_scaled.csv
"""

import argparse
import logging

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

SCORED_SHEET = 'ser_thr_all_norm_scaled_matrice'
RAW_SHEET = 'ser_thr_all_raw_matrices'
N_POS, N_AA = 9, 23          # 位置 -5..-1, +1..+4；残基 P G A C S T V I L M F Y W H K R Q N D E s t y


def read_matrix_sheet(xlsx_path, sheet):
    """读一张表 -> (激酶名列表, DataFrame 索引=激酶、列=位置+残基)。"""
    raw = pd.read_excel(xlsx_path, sheet_name=sheet, header=0, engine='openpyxl')
    raw = raw.dropna(axis=1, how='all')                 # 末尾可能有空列
    first = raw.columns[0]
    raw = raw.rename(columns={first: 'kinase'}).set_index('kinase')
    raw = raw.apply(pd.to_numeric, errors='coerce')
    if raw.isna().any().any():
        n = int(raw.isna().sum().sum())
        logging.warning(f"[{sheet}] 有 {n} 个非数值单元，已置 NaN（后续按缺失处理）")
    if raw.shape[1] != N_POS * N_AA:
        logging.warning(f"[{sheet}] 列数 {raw.shape[1]} != {N_POS * N_AA}（9 位置 × 23 残基），按实际列使用")
    return raw.index.tolist(), raw


def compute_st_favorability(raw_row):
    """官方 compute_st_favorability 的逐式复刻，输入一个激酶的 raw 行（207 列）。"""
    positions = ['-5', '-4', '-3', '-2', '-1', '1', '2', '3', '4']
    s_sum = sum(float(raw_row[f'{p}S']) for p in positions)
    t_sum = sum(float(raw_row[f'{p}T']) for p in positions)
    s_ctrl = 0.75 * s_sum - 0.25 * t_sum
    t_ctrl = 0.75 * t_sum - 0.25 * s_sum
    top = max(s_ctrl, t_ctrl)
    return s_ctrl / top, t_ctrl / top


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--xlsx', required=True, help='Johnson Supp Table 2 (xlsx)')
    parser.add_argument('--out', required=True, help='输出 CSV 路径')
    args = parser.parse_args()

    scored_kinases, scored = read_matrix_sheet(args.xlsx, SCORED_SHEET)
    raw_kinases, raw = read_matrix_sheet(args.xlsx, RAW_SHEET)
    if set(scored_kinases) != set(raw_kinases) or list(scored.columns) != list(raw.columns):
        logging.error("两张表的激酶集合或列不一致，检查 xlsx")
        raise SystemExit(1)
    if scored_kinases != raw_kinases:
        logging.info("两张表行序不同，raw 已按激酶名对齐到打分表")
        raw = raw.loc[scored_kinases]
    logging.info(f"PSSM: {len(scored_kinases)} 个激酶 × {scored.shape[1]} 列")

    out = scored.copy()
    s0, t0 = [], []
    for kinase in scored_kinases:
        sv, tv = compute_st_favorability(raw.loc[kinase])
        s0.append(sv)
        t0.append(tv)
    out.insert(0, 'S0', s0)
    out.insert(1, 'T0', t0)
    bad = ((np.array(s0) <= 0) | (np.array(t0) <= 0)).sum()
    if bad:
        logging.warning(f"{bad} 个激酶的 S0/T0 非正（log2 无定义），请人工核查")
    logging.info(f"S0/T0 范围: S0 [{min(s0):.4f}, {max(s0):.4f}] | T0 [{min(t0):.4f}, {max(t0):.4f}]")

    out.round(6).to_csv(args.out)
    logging.info(f"完成: 已写入 {args.out}（{out.shape[0]} 行 × {out.shape[1]} 列）")


if __name__ == '__main__':
    main()
