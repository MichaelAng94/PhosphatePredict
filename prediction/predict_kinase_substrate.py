#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
激酶-底物磷酸化关系预测：用定稿 checkpoint 对全部激酶 × 位点打分并保存结果。

复用 score_full_data.py 的协议复现、模型加载与打分链路
（检索谱/KL/结构先验注入、家族节点屏蔽、按激酶分块矩阵打分）。
输出：predictions/kinase_substrate_predictions.csv（全量，按激酶 × 位点分行）
      predictions/kinase_substrate_high_conf.csv（>= 阈值）
用法（WSL 项目根目录）：python3 prediction/predict_kinase_substrate.py
      [--ckpt model/xxx.pt] [--threshold 0.7] [--batch-sites 8192]
日志：logs/predict_ks_<时间戳>.log
"""

import argparse
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (str(PROJECT_ROOT / 'comparison'), str(PROJECT_ROOT / 'train')):
    if p not in sys.path:
        sys.path.insert(0, p)

LOG_PATH = str(PROJECT_ROOT / f"logs/predict_ks_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler(LOG_PATH, mode='a', encoding='utf-8'), logging.StreamHandler()],
)
log = logging.getLogger(__name__)

import compare_with_ksa as cmp

OUT_DIR = str(PROJECT_ROOT / 'prediction')


def load_scorer(ckpt):
    from contextlib import contextmanager

    @contextmanager
    def quiet():
        level = cmp.log.level
        cmp.log.setLevel(logging.ERROR)
        try:
            yield
        finally:
            cmp.log.setLevel(level)

    with quiet():
        data, dims, family_group_map, retrieval_log, _ = cmp.build_protocol()
        model = cmp.load_model(ckpt, dims, family_group_map, retrieval_log)
        model.kl_profile = cmp.load_kl_profile()
        model.struct_access = cmp.load_struct_access()
    return data, model


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', default=None, help='checkpoint；缺省用定稿模型')
    ap.add_argument('--threshold', type=float, default=0.7, help='高置信预测的分数下限')
    ap.add_argument('--batch-sites', type=int, default=8192, help='位点分块大小')
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    ckpt = args.ckpt or cmp.DEFAULT_CKPT
    data, model = load_scorer(ckpt)
    kinase_names = [str(n) for n in data['kinase'].node_names]
    site_names = [str(n) for n in data['site'].node_names]
    num_kinase, num_site = len(kinase_names), len(site_names)

    is_family = np.array([n.startswith('FAMILY_') for n in kinase_names])
    k_idx_all = np.asarray([i for i, n in enumerate(kinase_names) if not is_family[i]],
                           dtype=np.int64)
    log.info(f"图: 激酶 {num_kinase}（实体激酶 {len(k_idx_all)}），位点 {num_site}")

    site_arr = np.arange(num_site, dtype=np.int64)
    out_path = os.path.join(OUT_DIR, 'kinase_substrate_predictions.csv')
    header = True
    n_rows = n_high = 0
    for s0 in range(0, num_site, args.batch_sites):
        s_block = site_arr[s0:s0 + args.batch_sites]
        block = pd.DataFrame({
            'kinase_idx': np.repeat(k_idx_all, len(s_block)),
            'site_idx': np.tile(s_block, len(k_idx_all)),
        })
        preds = cmp.score_samples(model, data, block)
        probs = np.asarray(preds, dtype=np.float64).reshape(len(k_idx_all), len(s_block))
        n_rows += probs.size
        df = pd.DataFrame({
            'kinase': np.repeat([kinase_names[i] for i in k_idx_all], len(s_block)),
            'site': np.tile([site_names[j] for j in s_block], len(k_idx_all)),
            'probability': probs.ravel(),
        })
        df.to_csv(out_path, index=False, header=header, mode='a')
        header = False
        n_high += int((probs >= args.threshold).sum())
        log.info(f"位点 {s0 + len(s_block)}/{num_site}，累计对 {n_rows}")

    log.info(f"全量预测: {n_rows} 对（{len(k_idx_all)} 激酶 × {num_site} 位点）已保存 {out_path}")

    full = pd.read_csv(out_path)
    high = full[full['probability'] >= args.threshold].sort_values(
        'probability', ascending=False)
    high_path = os.path.join(OUT_DIR, 'kinase_substrate_high_conf.csv')
    high.to_csv(high_path, index=False)
    log.info(f"高置信预测 (>= {args.threshold}): {len(high)} 对，已保存 {high_path}")
    per_k = high.groupby('kinase').size().sort_values(ascending=False)
    if len(per_k):
        log.info(f"高置信逐激酶: 最多 {per_k.index[0]} {int(per_k.iloc[0])}，中位 {per_k.median():.0f}")


if __name__ == '__main__':
    main()
