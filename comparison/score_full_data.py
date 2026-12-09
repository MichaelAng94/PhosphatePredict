#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用定稿 checkpoint 对两份完整数据全量打分。

数据：CoPheeKSA 正/负样本全表；origin_data/sagephos 三个 CSV 合并。
全部行参与，不去重、不筛选；映射不上图节点的样本无法打分，只计数。
输出：comparison/full_eval_metrics.csv（每数据集一行）
      comparison/full_eval_predictions.csv（dataset / kinase / site / label / pred）
用法（WSL 项目根目录）：python3 comparison/score_full_data.py [--ckpt model/xxx.pt]
日志：logs/full_eval_<时间戳>.log
"""

import argparse
import logging
import os
import re
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (str(PROJECT_ROOT / 'comparison'), str(PROJECT_ROOT / 'train')):
    if p not in sys.path:
        sys.path.insert(0, p)

LOG_PATH = str(PROJECT_ROOT / f"logs/full_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler(LOG_PATH, mode='a', encoding='utf-8'), logging.StreamHandler()],
)
log = logging.getLogger(__name__)

import compare_with_ksa as cmp

SAGEPHOS_DIR = str(PROJECT_ROOT / 'origin_data/sagephos')
EPSD_GENE_MAP = str(PROJECT_ROOT / 'origin_data/mapping_epsd_to_gene.csv')
HGNC_TABLE = str(PROJECT_ROOT / 'origin_data/hgnc_complete_set.txt')
OUT_DIR = str(PROJECT_ROOT / 'comparison')
SAGE_MER = 11


@contextmanager
def quiet_cmp():
    """映射/加载时压掉复现脚本的中间日志，最终只报总样本、打分数、指标。"""
    level = cmp.log.level
    cmp.log.setLevel(logging.ERROR)
    try:
        yield
    finally:
        cmp.log.setLevel(level)


def calibration_threshold():
    for f in sorted((PROJECT_ROOT / 'logs').glob('train_trans_*.log'), reverse=True)[:8]:
        txt = f.read_text(encoding='utf-8', errors='replace')
        m = re.search(r'（阈值\s*([\d.]+)', txt)
        if m:
            return float(m.group(1))
    return 0.5


def load_scorer(ckpt):
    with quiet_cmp():
        data, dims, family_group_map, retrieval_log, _ = cmp.build_protocol()
        model = cmp.load_model(ckpt, dims, family_group_map, retrieval_log)
        model.kl_profile = cmp.load_kl_profile()
    return data, model


def map_copheeksa(kinase_to_idx, site_to_idx):
    with quiet_cmp():
        kinase_map = cmp.load_kinase_map(str(PROJECT_ROOT / 'origin_data/kinase_mapping_final.csv'))
        mdf = pd.read_csv(str(PROJECT_ROOT / 'origin_data/mapping_ensp_to_epsd.csv'))
    ensp_pos_to_epsd = {(str(r.ensp_id), int(r.position)): str(r.epsd_id)
                        for r in mdf.itertuples(index=False) if pd.notna(r.epsd_id)}

    dfs = [(fname, label, pd.read_csv(str(PROJECT_ROOT / 'CoPheeKSA' / fname), index_col=0))
           for fname, label in (('positive_KSA.csv', 1), ('negative_KSA.csv', 0))]
    total = sum(len(df) for _, _, df in dfs)
    names = sorted({n for _, _, df in dfs for n in df['kinases'].astype(str)})
    with quiet_cmp():
        kinase_resolve, _ = cmp.resolve_kinases(names, kinase_to_idx, kinase_map)

    rows = []
    for fname, label, df in dfs:
        with quiet_cmp():
            mapped = cmp.map_samples(df, label, kinase_resolve, site_to_idx,
                                     ensp_pos_to_epsd, None, fname)
        for r in mapped.itertuples(index=False):
            rows.append(dict(dataset='copheeksa', kinase=r.kinase_raw, site=r.site_id,
                             label=label, kinase_idx=r.kinase_idx, site_idx=r.site_idx))
    return rows, total


def map_sagephos(kinase_to_idx, site_to_idx, site_mers, site_names):
    with quiet_cmp():
        hg = pd.read_csv(HGNC_TABLE, sep='\t', dtype=str, low_memory=False)
    acc2sym = {}
    for r in hg[hg['uniprot_ids'].notna()].itertuples(index=False):
        for u in str(r.uniprot_ids).split(';'):
            acc2sym.setdefault(u.strip(), r.symbol)

    e2g = pd.read_csv(EPSD_GENE_MAP)
    acc2epsd = {}
    for r in e2g.itertuples(index=False):
        acc2epsd.setdefault(str(r.uniprot_id).strip().upper(), set()).add(str(r.epsd_id).strip())

    epsd_sites = {}
    for s in site_names:
        epsd, rest = str(s).split('_', 1)
        m = re.match(r'([STY])(\d+)$', rest)
        if m:
            epsd_sites.setdefault(epsd, []).append((int(m.group(2)), m.group(1), site_to_idx[s]))

    sag = pd.concat([pd.read_csv(os.path.join(SAGEPHOS_DIR, f'{n}.csv'),
                                 usecols=['kin_id', 'sub_id', 'position', '11_mer', 'label'])
                     for n in ('train', 'valid', 'test')], ignore_index=True)
    total = len(sag)

    def mer_agrees(mer, ref):
        if len(mer) != SAGE_MER or ref is None:
            return True
        return all(a == b for a, b in zip(mer, ref[2:13])
                   if a in cmp.WINDOW_AA and b in cmp.WINDOW_AA)

    def locate_site(row):
        cand = acc2epsd.get(str(row['sub_id']).strip().upper())
        if not cand:
            return None
        pos_graph = int(row['position']) + 1
        hits = [(pos, aa, sidx) for epsd in cand for pos, aa, sidx in epsd_sites.get(epsd, [])
                if pos == pos_graph]
        if not hits:
            return None
        if len(hits) == 1:
            return hits[0][2]
        mer = str(row['11_mer']).upper()
        for _, _, sidx in hits:
            if mer_agrees(mer, site_mers[sidx] if site_mers is not None else None):
                return sidx
        return None

    sag['node'] = sag['kin_id'].map(lambda u: acc2sym.get(str(u).strip()))
    sag['sidx'] = sag.apply(locate_site, axis=1)
    sag = sag[sag['node'].isin(kinase_to_idx) & sag['sidx'].notna()]

    rows = []
    for r in sag.itertuples(index=False):
        sidx = int(r.sidx)
        rows.append(dict(dataset='sagephos', kinase=r.node, site=str(site_names[sidx]),
                         label=int(r.label), kinase_idx=kinase_to_idx[r.node], site_idx=sidx))
    return rows, total


def score_rows(model, data, rows):
    if rows:
        with quiet_cmp():
            preds = cmp.score_samples(model, data, pd.DataFrame(rows))
        for row, p in zip(rows, preds):
            row['pred'] = float(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', default=None, help='checkpoint；缺省用定稿模型')
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    ckpt = args.ckpt or cmp.DEFAULT_CKPT
    threshold = calibration_threshold()
    data, model = load_scorer(ckpt)
    kinase_names = list(data['kinase'].node_names)
    site_names = list(data['site'].node_names)
    kinase_to_idx = {n: i for i, n in enumerate(kinase_names)}
    site_to_idx = {n: i for i, n in enumerate(site_names)}
    with quiet_cmp():
        site_mers = cmp.window_to_mers(getattr(data['site'], 'window', None))

    ksa_rows, ksa_total = map_copheeksa(kinase_to_idx, site_to_idx)
    sag_rows, sag_total = map_sagephos(kinase_to_idx, site_to_idx, site_mers, site_names)
    log.info(f"CoPheeKSA: 总 {ksa_total}，打分 {len(ksa_rows)}")
    log.info(f"SAGEPhos: 总 {sag_total}，打分 {len(sag_rows)}")

    score_rows(model, data, ksa_rows)
    score_rows(model, data, sag_rows)

    detail = pd.DataFrame(ksa_rows + sag_rows)
    metrics = []
    for ds, g in detail.groupby('dataset'):
        y = g['label'].to_numpy()
        s = g['pred'].to_numpy()
        yp = (s > threshold).astype(int)
        neg_mask = y == 0
        metrics.append({
            'dataset': ds, 'n_scored': len(g), 'n_pos': int((y == 1).sum()),
            'n_neg': int((y == 0).sum()), 'Acc': float((yp == y).mean()),
            'AUROC': float(roc_auc_score(y, s)) if len(set(y)) > 1 else None,
            'AUPRC': float(average_precision_score(y, s)),
            'FPR': float(yp[neg_mask].mean()) if neg_mask.any() else None,
            'threshold': threshold,
        })
    result = pd.DataFrame(metrics)
    for line in result.to_string(index=False).splitlines():
        log.info(line)
    result.to_csv(os.path.join(OUT_DIR, 'full_eval_metrics.csv'), index=False)
    detail[['dataset', 'kinase', 'site', 'label', 'pred']].to_csv(
        os.path.join(OUT_DIR, 'full_eval_predictions.csv'), index=False)
    log.info(f"结果已保存: {OUT_DIR}/full_eval_metrics.csv, full_eval_predictions.csv")


if __name__ == '__main__':
    main()
