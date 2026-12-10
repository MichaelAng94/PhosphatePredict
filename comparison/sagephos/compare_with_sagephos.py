#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
与 SAGEPhos（arXiv:2502.07384）的指标对照。

  A. 论文基线表：Acc / AUROC / AUPRC / FPR（百分数已归一化到 0-1）。
  B. 定稿模型的 cold-kinase 对照：测试划分激酶的未见正样本，配同位点换激酶负样本 1:1，
     协议复现与打分复用 comparison/compare_with_ksa.py。

用法（WSL 项目根目录）:
    python3 comparison/sagephos/compare_with_sagephos.py [--ckpt model/xxx.pt] [--pos-ratio 1]

日志: logs/compare_sagephos_<时间戳>.log
输出: sagephos_comparison.csv / cold_kinase_ours.json / per_sample_predictions.csv
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

SAGEPHOS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SAGEPHOS_DIR.parents[1]
for p in (str(PROJECT_ROOT), str(PROJECT_ROOT / 'train'), str(PROJECT_ROOT / 'comparison'), str(SAGEPHOS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

LOG_PATH = str(PROJECT_ROOT / f"logs/compare_sagephos_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_PATH, mode='a', encoding='utf-8'),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

import compare_with_ksa as cmp
import torch  # noqa: F401

# SAGEPhos 论文 Table 1 / Table 2 基线（Acc, AUROC, AUPRC, FPR）
PAPER_WARM = {
    'MusiteDeep':    (0.735, 0.785, 0.073, 0.264),
    'DeepPhos':      (0.585, 0.619, 0.620, 0.442),
    'PhosIDNSeq':    (0.518, 0.504, 0.518, 0.891),
    'PhosIDN':       (0.516, 0.509, 0.512, 0.937),
    'EMBER':         (0.534, 0.525, 0.059, 0.464),
    'Phosformer':    (0.546, 0.727, 0.736, 0.014),
    'Phosformer-ST': (0.647, 0.789, 0.790, 0.956),
    'SAGEPhos':      (0.806, 0.883, 0.862, 0.217),
}
PAPER_COLD_KINASE = {
    'MusiteDeep':    (0.683, 0.738, 0.064, 0.317),
    'DeepPhos':      (0.557, 0.578, 0.585, 0.519),
    'PhosIDNSeq':    (0.550, 0.485, 0.494, 0.891),
    'PhosIDN':       (0.550, 0.511, 0.507, 0.891),
    'EMBER':         (0.520, 0.486, 0.048, 0.048),
    'Phosformer':    (0.557, 0.723, 0.732, 0.015),
    'Phosformer-ST': (0.610, 0.727, 0.733, 0.949),
    'SAGEPhos':      (0.686, 0.769, 0.759, 0.224),
}
PAPER_COLD_SUBSTRATE = {
    'MusiteDeep':    (0.675, 0.222, 0.008, 0.318),
    'DeepPhos':      (0.595, 0.640, 0.606, 0.339),
    'PhosIDNSeq':    (0.525, 0.522, 0.528, 0.891),
    'PhosIDN':       (0.523, 0.510, 0.514, 0.922),
    'EMBER':         (0.494, 0.495, 0.062, 0.506),
    'Phosformer':    (0.552, 0.749, 0.757, 0.016),
    'Phosformer-ST': (0.635, 0.793, 0.797, 0.970),
    'SAGEPhos':      (0.791, 0.872, 0.853, 0.171),
}
METRIC_NAMES = ('Acc', 'AUROC', 'AUPRC', 'FPR')
SCENARIOS = (
    ('Warm Start', PAPER_WARM, False),
    ('Cold (Kinase)', PAPER_COLD_KINASE, True),
    ('Cold (Substrate)', PAPER_COLD_SUBSTRATE, False),
)


def logit_threshold():
    """val 校准的判定阈值；读不到退回 0.5。"""
    import re as _re
    log_dir = PROJECT_ROOT / 'logs'
    for f in sorted(log_dir.glob('train_trans_*.log'), reverse=True)[:8]:
        txt = f.read_text(encoding='utf-8', errors='replace')
        m = _re.search(r'F1\s*=\s*[\d.]+（阈值\s*([\d.]+)', txt) or \
            _re.search(r'thr=([\d.]+)', txt[txt.find('最终测试集性能'):] if '最终测试集性能' in txt else txt)
        if m:
            thr = float(m.group(1))
            log.info(f"判定阈值 {thr}（val 校准，来自 {f.name}）")
            return thr
    log.warning("未在训练日志中找到 val 校准阈值，FPR/Acc 用 0.5")
    return 0.5


def eval_cold_kinase(pos, neg, threshold, pos_ratio):
    """测试划分激酶的未见正样本 + 同层负样本，1:pos_ratio。"""
    from sklearn.metrics import roc_auc_score, average_precision_score

    test_pos = pos[(pos['layer'] == 'test') & (~pos['in_train'].astype(bool))]
    test_neg = neg[neg['layer'] == 'test']
    n_target = int(len(test_pos) * pos_ratio)
    if len(test_neg) > n_target > 0:
        rng = np.random.RandomState(cmp.RANDOM_SEED)
        test_neg = test_neg.iloc[rng.choice(len(test_neg), n_target, replace=False)]
    y = np.r_[np.ones(len(test_pos)), np.zeros(len(test_neg))]
    s = np.r_[test_pos['pred'].to_numpy(), test_neg['pred'].to_numpy()]
    yp = (s > threshold).astype(int)
    neg_mask = y == 0
    m = {
        'Acc': float((yp == y).mean()),
        'AUROC': float(roc_auc_score(y, s)) if len(set(y)) > 1 else None,
        'AUPRC': float(average_precision_score(y, s)),
        'FPR': float(yp[neg_mask].mean()) if neg_mask.any() else None,
        'n_pos': int(len(test_pos)), 'n_neg': int(len(test_neg)), 'threshold': threshold,
    }
    detail = pd.concat([
        test_pos.assign(label=1),
        test_neg.assign(label=0),
    ], ignore_index=True)
    return m, detail


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', default=None, help='checkpoint；缺省取 cmp.DEFAULT_CKPT')
    ap.add_argument('--pos-ratio', type=float, default=1.0,
                    help='负样本配比（负:正），SAGEPhos 为 1.0')
    ap.add_argument('--out-dir', default=str(SAGEPHOS_DIR))
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    log.info(f"日志文件: {LOG_PATH}")

    log.info("步骤1: 复用 compare_with_ksa 全流程（协议复现 + CoPheeKSA 数据映射 + 打分）")
    cmp_out = os.path.join(args.out_dir, '_ksa_run')
    old_argv = sys.argv
    sys.argv = ['compare_with_ksa.py',
                *(('--ckpt', args.ckpt) if args.ckpt else ()),
                '--data-dir', str(PROJECT_ROOT / 'CoPheeKSA'),
                '--mapping', str(PROJECT_ROOT / 'origin_data/mapping_ensp_to_epsd.csv'),
                '--kinase-map', str(PROJECT_ROOT / 'origin_data/kinase_mapping_final.csv'),
                '--out-dir', cmp_out]
    try:
        cmp.main()
    finally:
        sys.argv = old_argv
    df = pd.read_csv(os.path.join(cmp_out, 'per_sample_predictions.csv'))
    threshold = logit_threshold()
    pos_map, neg_map = df[df.label == 1].copy(), df[df.label == 0].copy()
    log.info("步骤2: kinase-cold 对照（测试划分激酶 + 同位点负样本）")
    ours, detail = eval_cold_kinase(pos_map, neg_map, threshold, args.pos_ratio)
    log.info(f"HGT+Trans (ours, kinase-cold): Acc={ours['Acc']:.4f} AUROC={ours['AUROC']:.4f} "
             f"AUPRC={ours['AUPRC']:.4f} FPR={ours['FPR']:.4f} @thr={threshold} "
             f"（正 {ours['n_pos']}，负 {ours['n_neg']}）")

    log.info("步骤3: 论文基线对照表")
    rows = []
    for scenario, table, ours_ok in SCENARIOS:
        for method, vals in table.items():
            rows.append({'Method': method, 'Scenario': scenario, 'Source': 'SAGEPhos paper',
                         **dict(zip(METRIC_NAMES, vals))})
        if ours_ok:
            rows.append({'Method': 'HGT+Trans (ours)', 'Scenario': scenario, 'Source': 'this work',
                         'Acc': ours['Acc'], 'AUROC': ours['AUROC'], 'AUPRC': ours['AUPRC'],
                         'FPR': ours['FPR'],
                         'note': f"正 {ours['n_pos']} / 负 {ours['n_neg']} @thr {threshold}"})
        else:
            rows.append({'Method': 'HGT+Trans (ours)', 'Scenario': scenario, 'Source': 'this work',
                         'note': 'P2 重训模型结果见 sagephos_inductive_metrics.json'})
    out = pd.DataFrame(rows)
    for line in out.to_string(index=False).splitlines():
        log.info(line)
    out.to_csv(os.path.join(args.out_dir, 'sagephos_comparison.csv'), index=False)
    with open(os.path.join(args.out_dir, 'cold_kinase_ours.json'), 'w') as f:
        json.dump(ours, f, indent=2)
    detail.to_csv(os.path.join(args.out_dir, 'per_sample_predictions.csv'), index=False)
    log.info(f"结果已保存: {args.out_dir}/sagephos_comparison.csv, cold_kinase_ours.json, per_sample_predictions.csv")


if __name__ == '__main__':
    main()
