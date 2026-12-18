#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用定稿 checkpoint 对四份完整数据全量打分，并与 AFK 做同池对照。

数据：CoPheeKSA 正/负样本全表；origin_data/sagephos 三个 CSV 合并；
      comparison/darkin/Formatted_Kinase_Substrate_Dataset.csv 全表；
      origin_data/kinoplex_assign_pairs.csv（data_prep/build_kinoplex_assign.py 产出）；
      origin_data/afk_scores.npz（data_prep/build_afk_matrix.py 产出）。
全部行参与，不去重、不筛选；映射到图节点的样本参与打分，日志报总数与打分数。
输出：comparison/full_eval_metrics.csv（每数据集一行）
      comparison/full_eval_predictions.csv（dataset / kinase / site / label / pred）
      comparison/darkin_macro_ap.csv（DARKIN 逐激酶 AP）
      comparison/darkin_eval_metrics.csv（DARKIN 汇总）
      comparison/darkin_vs_paper.csv（DARKIN macro AP 论文对照）
      comparison/kinoplex_per_kinase.csv（KinoPlex 逐激酶 AP）
      comparison/kinoplex_eval_metrics.csv（KinoPlex 汇总）
      comparison/afk_eval_metrics.csv（AFK 同池对照与一致性汇总）
      comparison/afk_per_kinase.csv（AFK 同池逐激酶对照）
      comparison/afk_agreement.csv（AFK 逐位点一致性）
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

import numpy as np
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
DARKIN_DIR = str(PROJECT_ROOT / 'comparison/darkin')
EPSD_GENE_MAP = str(PROJECT_ROOT / 'origin_data/mapping_epsd_to_gene.csv')
HGNC_TABLE = str(PROJECT_ROOT / 'origin_data/hgnc_complete_set.txt')
OUT_DIR = str(PROJECT_ROOT / 'comparison')
SAGE_MER = 11
DARKIN_MER = 15
DARKIN_ALIASES = {'STK39': 'STLK3'}
KINOPLEX_PAIRS = str(PROJECT_ROOT / 'origin_data/kinoplex_assign_pairs.csv')
KINOPLEX_POOL = str(PROJECT_ROOT / 'origin_data/kinoplex_pool_sites.csv')
AFK_NPZ = str(PROJECT_ROOT / 'origin_data/afk_scores.npz')
PAPER_DARKIN_AP = [
    ('SaProt (cls)', 0.1800, '论文测试折 · BZSM+Family+Group+EC'),
    ('Esm1B (cls)', 0.1769, '论文测试折 · BZSM+Family+Group+EC'),
    ('Esm1v (cls)', 0.1734, '论文测试折 · BZSM+Family+Group+EC'),
    ('ProtT5-XL', 0.1731, '论文测试折 · BZSM+Family+Group+EC'),
    ('Esm2 (avg)', 0.1638, '论文测试折 · BZSM+Family+Group+EC'),
    ('Ankh-Large', 0.1594, '论文测试折 · BZSM+Family+Group+EC'),
    ('ProtGPT2', 0.1557, '论文测试折 · BZSM+Family+Group+EC'),
    ('TAPE', 0.1455, '论文测试折 · BZSM+Family+Group+EC'),
    ('DistilProtBERT (cls)', 0.1441, '论文测试折 · BZSM+Family+Group+EC'),
    ('ProteinBERT', 0.1359, '论文测试折 · BZSM+Family+Group+EC'),
    ('ProtVec', 0.1354, '论文测试折 · BZSM+Family+Group+EC'),
    ('3-NN (ProtVec/TAPE)', 0.1230, '论文测试折 · kNN'),
    ('OneHotEnc', 0.1098, '论文测试折 · BZSM+Family+Group+EC'),
]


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
        data, dims, family_group_map, retrieval_log, split = cmp.build_protocol()
        model = cmp.load_model(ckpt, dims, family_group_map, retrieval_log)
        model.kl_profile = cmp.load_kl_profile()
        model.struct_access = cmp.load_struct_access()
    return data, model, split


def hgnc_acc2sym():
    with quiet_cmp():
        hg = pd.read_csv(HGNC_TABLE, sep='\t', dtype=str, low_memory=False)
    acc2sym = {}
    for r in hg[hg['uniprot_ids'].notna()].itertuples(index=False):
        for u in str(r.uniprot_ids).split(';'):
            acc2sym.setdefault(u.strip(), r.symbol)
    return acc2sym


def epsd_acc_sites(site_to_idx):
    e2g = pd.read_csv(EPSD_GENE_MAP)
    acc2epsd = {}
    for r in e2g.itertuples(index=False):
        acc2epsd.setdefault(str(r.uniprot_id).strip().upper(), set()).add(str(r.epsd_id).strip())
    epsd_sites = {}
    for s in site_to_idx:
        epsd, rest = str(s).split('_', 1)
        m = re.match(r'([STY])(\d+)$', rest)
        if m:
            epsd_sites.setdefault(epsd, []).append((int(m.group(2)), m.group(1), s))
    return acc2epsd, epsd_sites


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
    acc2sym = hgnc_acc2sym()
    acc2epsd, epsd_sites = epsd_acc_sites(site_to_idx)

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
        hits = [(pos, aa, s) for epsd in cand for pos, aa, s in epsd_sites.get(epsd, [])
                if pos == pos_graph]
        if not hits:
            return None
        if len(hits) == 1:
            return site_to_idx[hits[0][2]]
        mer = str(row['11_mer']).upper()
        for _, _, s in hits:
            if mer_agrees(mer, site_mers[site_to_idx[s]] if site_mers is not None else None):
                return site_to_idx[s]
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


def map_darkin(kinase_to_idx, site_to_idx, site_mers):
    acc2sym = hgnc_acc2sym()
    acc2epsd, epsd_sites = epsd_acc_sites(site_to_idx)

    dk = pd.read_csv(os.path.join(DARKIN_DIR, 'Formatted_Kinase_Substrate_Dataset.csv'), dtype=str)
    site_mer_of = {}
    kinase_accs = set()
    pairs = []
    for acc, rsd, mer, kids in dk[['SUB_ACC_ID', 'SUB_MOD_RSD', 'SITE_+/-7_AA',
                                   'KINASE_ACC_IDS']].itertuples(index=False, name=None):
        acc = str(acc).strip().upper()
        rsd = str(rsd).strip().upper()
        site_mer_of.setdefault((acc, rsd), str(mer))
        for k in re.split(r'[;,]', str(kids)):
            k = str(k).strip().upper()
            if k:
                kinase_accs.add(k)
                pairs.append((acc, rsd, k))
    total = len(pairs)

    ksym_of = {}
    for k in kinase_accs:
        sym = acc2sym.get(k) or DARKIN_ALIASES.get(k)
        if sym in kinase_to_idx:
            ksym_of[k] = sym

    def mer_agrees(mer, ref):
        if len(mer) != DARKIN_MER or ref is None:
            return True
        return all(a == b for a, b in zip(mer.upper(), ref)
                   if a in cmp.WINDOW_AA and b in cmp.WINDOW_AA)

    def locate_site(acc, rsd, mer):
        m = re.match(r'([STY])(\d+)$', rsd)
        if not m:
            return None
        hits = [(pos, aa, s) for epsd in acc2epsd.get(acc, ())
                for pos, aa, s in epsd_sites.get(epsd, [])
                if pos == int(m.group(2)) and aa == m.group(1)]
        if not hits:
            return None
        if len(hits) > 1:
            for _, _, s in hits:
                if mer_agrees(mer, site_mers[site_to_idx[s]] if site_mers is not None else None):
                    return s
            return hits[0][2]
        return hits[0][2]

    site_of = {}
    for (acc, rsd), mer in site_mer_of.items():
        s = locate_site(acc, rsd, mer)
        if s is not None:
            site_of[(acc, rsd)] = s

    cand_sites = sorted({site_to_idx[s] for s in site_of.values()})
    rows = []
    positives = {}
    for acc, rsd, k in pairs:
        sym = ksym_of.get(k)
        s = site_of.get((acc, rsd))
        if sym is None or s is None:
            continue
        kidx = kinase_to_idx[sym]
        sidx = site_to_idx[s]
        rows.append(dict(dataset='darkin', kinase=sym, site=s, label=1,
                         kinase_idx=kidx, site_idx=sidx))
        positives.setdefault(kidx, set()).add(sidx)
    return rows, total, ksym_of, positives, cand_sites


def score_rows(model, data, rows):
    if rows:
        with quiet_cmp():
            preds = cmp.score_samples(model, data, pd.DataFrame(rows))
        for row, p in zip(rows, preds):
            row['pred'] = float(p)


def eval_darkin(model, data, mapped, threshold, kinase_names):
    rows, total, ksym_of, positives, cand_sites = mapped
    kidx_list = sorted(positives)
    nk, ns = len(kidx_list), len(cand_sites)
    mat_df = pd.DataFrame({'kinase_idx': np.repeat(np.asarray(kidx_list, dtype=np.int64), ns),
                          'site_idx': np.tile(np.asarray(cand_sites, dtype=np.int64), nk)})
    with quiet_cmp():
        preds = cmp.score_samples(model, data, mat_df)
    matrix = np.asarray(preds, dtype=np.float64).reshape(nk, ns)
    row_of = {k: i for i, k in enumerate(kidx_list)}
    col_of = {s: j for j, s in enumerate(cand_sites)}
    for r in rows:
        r['pred'] = float(matrix[row_of[r['kinase_idx']], col_of[r['site_idx']]])

    meta = pd.read_csv(os.path.join(DARKIN_DIR, 'Curated_557_kinase_dataset.csv'),
                       dtype=str, low_memory=False)
    dark_of = dict(zip(meta['Entry'], meta['IDG_dark']))
    acc_of_sym = {}
    for acc, sym in ksym_of.items():
        acc_of_sym.setdefault(sym, acc)

    per_k = []
    for kidx in kidx_list:
        sym = kinase_names[kidx]
        acc = acc_of_sym.get(sym, '')
        y = np.zeros(ns)
        y[[col_of[s] for s in positives[kidx]]] = 1
        per_k.append({
            'kinase': sym, 'uniprot': acc, 'is_dark': int(dark_of.get(acc) == '1'),
            'n_pos': len(positives[kidx]),
            'ap': float(average_precision_score(y, matrix[row_of[kidx]])),
        })
    ap_df = pd.DataFrame(per_k)

    scores = np.array([r['pred'] for r in rows])
    summary = {
        'dataset': 'darkin', 'n_pairs': total, 'n_scored': len(rows),
        'threshold': threshold,
        'hit_rate_05': float((scores > 0.5).mean()),
        'hit_rate_cal': float((scores > threshold).mean()),
        'macro_ap': float(ap_df['ap'].mean()), 'median_ap': float(ap_df['ap'].median()),
        'n_ap_kinases': len(ap_df), 'n_candidate_sites': ns,
    }
    vs = [dict(method='本模型（完整候选口径）', macro_ap=summary['macro_ap'],
               note='全部定位激酶 × 全部定位位点')]
    vs += [dict(method=m, macro_ap=v, note=n) for m, v, n in PAPER_DARKIN_AP]
    context = dict(kidx_list=kidx_list, cand_sites=cand_sites, matrix=matrix,
                   row_of=row_of, col_of=col_of, positives=positives, dark_of=dark_of)
    return ap_df, pd.DataFrame([summary]), pd.DataFrame(vs), context


def map_kinoplex(kinase_to_idx, site_to_idx):
    if not (os.path.exists(KINOPLEX_PAIRS) and os.path.exists(KINOPLEX_POOL)):
        log.warning(f"KinoPlex 归属文件不存在，跳过: {KINOPLEX_PAIRS}")
        return [], 0, []
    pairs = pd.read_csv(KINOPLEX_PAIRS, dtype=str)
    pool = pd.read_csv(KINOPLEX_POOL, dtype=str)
    total = len(pairs)
    pool_idx = sorted(site_to_idx[s] for s in pool['site'] if s in site_to_idx)
    rows = []
    for r in pairs.itertuples(index=False):
        kidx = kinase_to_idx.get(str(r.kinase))
        sidx = site_to_idx.get(str(r.site))
        if kidx is None or sidx is None:
            continue
        rows.append(dict(dataset='kinoplex', kinase=str(r.kinase), site=str(r.site),
                         label=1, kinase_idx=kidx, site_idx=sidx))
    return rows, total, pool_idx


def eval_kinoplex(model, data, mapped, threshold, kinase_names):
    rows, total, pool_idx = mapped
    if not rows:
        return pd.DataFrame(), pd.DataFrame(), rows
    positives = {}
    for r in rows:
        positives.setdefault(r['kinase_idx'], set()).add(r['site_idx'])
    kidx_list = sorted(positives)
    nk, ns = len(kidx_list), len(pool_idx)
    mat_df = pd.DataFrame({'kinase_idx': np.repeat(np.asarray(kidx_list, dtype=np.int64), ns),
                           'site_idx': np.tile(np.asarray(pool_idx, dtype=np.int64), nk)})
    with quiet_cmp():
        preds = cmp.score_samples(model, data, mat_df)
    matrix = np.asarray(preds, dtype=np.float64).reshape(nk, ns)
    row_of = {k: i for i, k in enumerate(kidx_list)}
    col_of = {s: j for j, s in enumerate(pool_idx)}
    for r in rows:
        r['pred'] = float(matrix[row_of[r['kinase_idx']], col_of[r['site_idx']]])

    meta = pd.read_csv(os.path.join(DARKIN_DIR, 'Curated_557_kinase_dataset.csv'),
                       dtype=str, low_memory=False)
    dark_of_acc = dict(zip(meta['Entry'], meta['IDG_dark']))
    acc_of_sym = {}
    for acc, sym in zip(meta['Entry'], meta['HGNC_name']):
        if pd.notna(sym):
            acc_of_sym.setdefault(str(sym), str(acc))

    per_k = []
    for kidx in kidx_list:
        sym = kinase_names[kidx]
        acc = acc_of_sym.get(sym, '')
        y = np.zeros(ns)
        y[[col_of[s] for s in positives[kidx]]] = 1
        per_k.append({
            'kinase': sym, 'uniprot': acc, 'is_dark': int(dark_of_acc.get(acc) == '1'),
            'n_assigned': len(positives[kidx]),
            'ap': float(average_precision_score(y, matrix[row_of[kidx]])),
        })
    ap_df = pd.DataFrame(per_k)

    scores = np.array([r['pred'] for r in rows])
    summary = {
        'dataset': 'kinoplex', 'n_pairs': total, 'n_scored': len(rows),
        'threshold': threshold,
        'hit_rate_05': float((scores > 0.5).mean()),
        'hit_rate_cal': float((scores > threshold).mean()),
        'macro_ap': float(ap_df['ap'].mean()), 'median_ap': float(ap_df['ap'].median()),
        'n_ap_kinases': len(ap_df), 'n_candidate_sites': ns,
    }
    return ap_df, pd.DataFrame([summary]), rows


def map_afk(kinase_to_idx, site_to_idx):
    if not os.path.exists(AFK_NPZ):
        log.warning(f"AFK 矩阵不存在，跳过: {AFK_NPZ}")
        return None
    with np.load(AFK_NPZ, allow_pickle=False) as z:
        kinases = [str(x) for x in z['kinases']]
        sites = [str(x) for x in z['sites']]
        kcols = [i for i, k in enumerate(kinases) if k in kinase_to_idx]
        srows = [i for i, s in enumerate(sites) if s in site_to_idx]
        if not kcols or not srows:
            return None
        scores = np.asarray(z['scores'], dtype=np.float32)[np.ix_(srows, kcols)]
        mapped = {
            'scores': scores,
            'kinases': [kinases[i] for i in kcols],
            'sites': [sites[i] for i in srows],
            'kinase_idx': np.asarray([kinase_to_idx[kinases[i]] for i in kcols], dtype=np.int64),
            'site_idx': np.asarray([site_to_idx[sites[i]] for i in srows], dtype=np.int64),
            'accessions': [str(x) for x in z['kinase_accessions'][kcols]],
            'confidence': np.asarray(z['site_prediction_confidence'], dtype=np.float32)[srows],
            'confidence_class': np.asarray(z['confidence_classification'], dtype=str)[srows],
            'n_input_kinases': len(kinases), 'n_input_sites': len(sites),
        }
    mapped['kpos'] = {int(k): i for i, k in enumerate(mapped['kinase_idx'])}
    mapped['spos'] = {int(s): i for i, s in enumerate(mapped['site_idx'])}
    mapped['acc_of_kidx'] = {int(k): a for k, a in zip(mapped['kinase_idx'], mapped['accessions'])}
    return mapped


def tied_ranks(x):
    order = np.argsort(x, kind='stable')
    sorted_x = x[order]
    ranks = np.empty(len(x), dtype=np.float64)
    start = 0
    for end in range(1, len(x) + 1):
        if end == len(x) or sorted_x[end] != sorted_x[start]:
            ranks[order[start:end]] = (start + end + 1) / 2.0
            start = end
    return ranks


def spearman(x, y):
    rx, ry = tied_ranks(x), tied_ranks(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = np.sqrt(np.dot(rx, rx) * np.dot(ry, ry))
    return float(np.dot(rx, ry) / denom) if denom > 0 else np.nan


def top_overlap(x, y, k):
    k = min(k, len(x))
    a = set(np.argsort(-x, kind='stable')[:k])
    b = set(np.argsort(-y, kind='stable')[:k])
    return len(a & b) / k


def rank_of(column, row):
    target = column[row]
    return float(1 + np.sum(column > target) + 0.5 * (np.sum(column == target) - 1))


def rank_metrics(frame):
    out = {}
    for method in ('model', 'afk'):
        ranks = frame[f'{method}_rank'].to_numpy(dtype=float)
        out[f'{method}_median_rank'] = float(np.median(ranks)) if len(ranks) else np.nan
        for k in (1, 5, 10):
            out[f'{method}_top{k}'] = float((ranks <= k).mean()) if len(ranks) else np.nan
    return out


def eval_afk(model, data, mapped, darkin_context, full_model_macro, kinase_names, split):
    if mapped is None:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    kidx_list = darkin_context['kidx_list']
    cand_sites = darkin_context['cand_sites']
    model_matrix = darkin_context['matrix']
    row_of, col_of = darkin_context['row_of'], darkin_context['col_of']
    positives = darkin_context['positives']
    common_k = [k for k in kidx_list if k in mapped['kpos']]
    if not common_k:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    common_sites = [s for s in cand_sites if s in mapped['spos']]

    model_sub = model_matrix[[row_of[k] for k in common_k], :]
    afk_sub = np.full(model_sub.shape, np.nan, dtype=np.float32)
    source_scores = mapped['scores'][np.ix_([mapped['spos'][s] for s in common_sites],
                                            [mapped['kpos'][k] for k in common_k])].T
    afk_sub[np.ix_(np.arange(len(common_k)), [col_of[s] for s in common_sites])] = source_scores
    afk_sub = np.where(np.isfinite(afk_sub), afk_sub, -1.0)
    common_row = {k: i for i, k in enumerate(common_k)}

    pair_records = []
    conf_of_site = {int(s): str(c) for s, c in zip(mapped['site_idx'], mapped['confidence_class'])}
    for k in common_k:
        i = common_row[k]
        for s in sorted(positives[k]):
            j = col_of[s]
            pair_records.append({
                'kinase_idx': k, 'site_idx': s,
                'model_rank': rank_of(model_sub[:, j], i),
                'afk_rank': rank_of(afk_sub[:, j], i),
                'confidence': conf_of_site.get(s, 'unmapped'),
            })
    pair_df = pd.DataFrame(pair_records)

    per_k = []
    for k in common_k:
        i = common_row[k]
        y = np.zeros(len(cand_sites), dtype=np.int8)
        y[[col_of[s] for s in positives[k]]] = 1
        pairs = pair_df[pair_df['kinase_idx'] == k]
        acc = mapped['acc_of_kidx'].get(k, '')
        per_k.append({
            'kinase_idx': k, 'kinase': kinase_names[k], 'uniprot': acc,
            'is_dark': int(darkin_context['dark_of'].get(acc) == '1'),
            'n_pos': len(positives[k]),
            'n_pos_afk': sum(s in mapped['spos'] for s in positives[k]),
            'model_ap': float(average_precision_score(y, model_sub[i])),
            'afk_ap': float(average_precision_score(y, afk_sub[i])),
            **rank_metrics(pairs),
        })
    per_k = pd.DataFrame(per_k)

    def summary_row(section, label, kinases, pairs, full_ap=np.nan):
        row = {
            'section': section, 'slice': label, 'n_kinases': len(kinases),
            'n_pos': len(pairs), 'n_candidate_sites': len(cand_sites),
            'n_afk_sites': len(common_sites), 'model_macro_ap_all': full_ap,
        }
        if len(kinases):
            row.update({
                'model_macro_ap': float(kinases['model_ap'].mean()),
                'afk_macro_ap': float(kinases['afk_ap'].mean()),
                'model_median_ap': float(kinases['model_ap'].median()),
                'afk_median_ap': float(kinases['afk_ap'].median()),
            })
        row.update(rank_metrics(pairs))
        return row

    summary = [summary_row('darkin', 'all', per_k, pair_df, full_model_macro)]
    for label, mask in (('dark', per_k['is_dark'] == 1), ('non_dark', per_k['is_dark'] == 0)):
        ks = per_k[mask]
        summary.append(summary_row('darkin', label, ks,
                                   pair_df[pair_df['kinase_idx'].isin(ks['kinase_idx'])]))
    for label, pairs in pair_df.groupby('confidence'):
        row = {'section': 'confidence', 'slice': str(label),
               'n_kinases': pairs['kinase_idx'].nunique(), 'n_pos': len(pairs),
               'n_candidate_sites': len(cand_sites), 'n_afk_sites': len(common_sites)}
        row.update(rank_metrics(pairs))
        summary.append(row)

    layer_of = cmp.kinase_layer_table(split)
    cold = per_k[per_k['kinase_idx'].map(lambda k: layer_of.get(k) != 'train')]
    cold_pairs = pair_df[pair_df['kinase_idx'].isin(cold['kinase_idx'])]
    cold_row = summary_row('darkin', 'cold', cold, cold_pairs)
    log.info(f"AFK 冷启动: 激酶 {len(cold)}，模型 macro AP {cold_row.get('model_macro_ap', np.nan):.4f}，"
             f"AFK macro AP {cold_row.get('afk_macro_ap', np.nan):.4f}，"
             f"模型中位秩 {cold_row['model_median_rank']:.1f}，AFK 中位秩 {cold_row['afk_median_rank']:.1f}")

    nk, ns = len(mapped['kinase_idx']), len(mapped['site_idx'])
    mat_df = pd.DataFrame({'kinase_idx': np.repeat(mapped['kinase_idx'], ns),
                           'site_idx': np.tile(mapped['site_idx'], nk)})
    with quiet_cmp():
        preds = cmp.score_samples(model, data, mat_df)
    model_full = np.asarray(preds, dtype=np.float64).reshape(nk, ns)
    afk_full = mapped['scores'].T
    agreement = []
    for j, site in enumerate(mapped['sites']):
        valid = np.isfinite(afk_full[:, j]) & np.isfinite(model_full[:, j])
        n = int(valid.sum())
        if n < 3:
            continue
        x, y = model_full[valid, j], afk_full[valid, j]
        agreement.append({
            'site': site, 'n_kinases': n, 'spearman': spearman(x, y),
            'top1_match': int(np.argmax(x) == np.argmax(y)),
            'top5_overlap': top_overlap(x, y, 5), 'top10_overlap': top_overlap(x, y, 10),
            'site_prediction_confidence': float(mapped['confidence'][j]),
            'confidence_classification': str(mapped['confidence_class'][j]),
        })
    agreement = pd.DataFrame(agreement)
    if not agreement.empty:
        summary.append({
            'section': 'agreement', 'slice': 'all', 'n_pos': len(agreement),
            'mean_spearman': float(agreement['spearman'].mean()),
            'median_spearman': float(agreement['spearman'].median()),
            'top1_match': float(agreement['top1_match'].mean()),
            'mean_top5_overlap': float(agreement['top5_overlap'].mean()),
            'mean_top10_overlap': float(agreement['top10_overlap'].mean()),
        })
    return per_k.drop(columns=['kinase_idx']), pd.DataFrame(summary), agreement


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', default=None, help='checkpoint；缺省用定稿模型')
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    ckpt = args.ckpt or cmp.DEFAULT_CKPT
    threshold = calibration_threshold()
    data, model, split = load_scorer(ckpt)
    kinase_names = list(data['kinase'].node_names)
    site_names = list(data['site'].node_names)
    kinase_to_idx = {n: i for i, n in enumerate(kinase_names)}
    site_to_idx = {n: i for i, n in enumerate(site_names)}
    with quiet_cmp():
        site_mers = cmp.window_to_mers(getattr(data['site'], 'window', None))

    ksa_rows, ksa_total = map_copheeksa(kinase_to_idx, site_to_idx)
    sag_rows, sag_total = map_sagephos(kinase_to_idx, site_to_idx, site_mers, site_names)
    darkin_mapped = map_darkin(kinase_to_idx, site_to_idx, site_mers)
    kinoplex_mapped = map_kinoplex(kinase_to_idx, site_to_idx)
    afk_mapped = map_afk(kinase_to_idx, site_to_idx)
    log.info(f"CoPheeKSA: 总 {ksa_total}，打分 {len(ksa_rows)}")
    log.info(f"SAGEPhos: 总 {sag_total}，打分 {len(sag_rows)}")
    log.info(f"DARKIN: 总 {darkin_mapped[1]}，打分 {len(darkin_mapped[0])}")
    log.info(f"KinoPlex: 总 {kinoplex_mapped[1]}，打分 {len(kinoplex_mapped[0])}")
    if afk_mapped is not None:
        log.info(f"AFK: 位点 {len(afk_mapped['sites'])}/{afk_mapped['n_input_sites']}，"
                 f"激酶 {len(afk_mapped['kinases'])}/{afk_mapped['n_input_kinases']}")

    score_rows(model, data, ksa_rows)
    score_rows(model, data, sag_rows)
    darkin_ap, darkin_summary, darkin_vs, darkin_context = eval_darkin(
        model, data, darkin_mapped, threshold, kinase_names)
    for line in darkin_summary.to_string(index=False).splitlines():
        log.info(line)
    kinoplex_ap, kinoplex_summary, kinoplex_rows = eval_kinoplex(
        model, data, kinoplex_mapped, threshold, kinase_names)
    if not kinoplex_summary.empty:
        for line in kinoplex_summary.to_string(index=False).splitlines():
            log.info(line)
    afk_per_k, afk_summary, afk_agreement = eval_afk(
        model, data, afk_mapped, darkin_context, darkin_summary.iloc[0]['macro_ap'],
        kinase_names, split)
    if not afk_summary.empty:
        for line in afk_summary.to_string(index=False).splitlines():
            log.info(line)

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
    pd.DataFrame(ksa_rows + sag_rows + darkin_mapped[0] + kinoplex_rows)[
        ['dataset', 'kinase', 'site', 'label', 'pred']].to_csv(
        os.path.join(OUT_DIR, 'full_eval_predictions.csv'), index=False)
    darkin_ap.to_csv(os.path.join(OUT_DIR, 'darkin_macro_ap.csv'), index=False)
    darkin_summary.to_csv(os.path.join(OUT_DIR, 'darkin_eval_metrics.csv'), index=False)
    darkin_vs.to_csv(os.path.join(OUT_DIR, 'darkin_vs_paper.csv'), index=False)
    if not kinoplex_ap.empty:
        kinoplex_ap.to_csv(os.path.join(OUT_DIR, 'kinoplex_per_kinase.csv'), index=False)
        kinoplex_summary.to_csv(os.path.join(OUT_DIR, 'kinoplex_eval_metrics.csv'), index=False)
    if not afk_summary.empty:
        afk_per_k.to_csv(os.path.join(OUT_DIR, 'afk_per_kinase.csv'), index=False)
        afk_summary.to_csv(os.path.join(OUT_DIR, 'afk_eval_metrics.csv'), index=False)
        afk_agreement.to_csv(os.path.join(OUT_DIR, 'afk_agreement.csv'), index=False)
        log.info(f"AFK 结果已保存: {OUT_DIR}/afk_eval_metrics.csv, afk_per_kinase.csv, afk_agreement.csv")
    log.info(f"结果已保存: {OUT_DIR}/full_eval_metrics.csv, full_eval_predictions.csv, "
             f"darkin_macro_ap.csv, darkin_eval_metrics.csv, darkin_vs_paper.csv, "
             f"kinoplex_per_kinase.csv, kinoplex_eval_metrics.csv")


if __name__ == '__main__':
    main()
