#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
用定稿的 HGT+Trans checkpoint 给本地 CoPheeKSA 完整数据打分，并与论文指标做表格对照。
协议见 docs/CoPheeKSA_简单指标对照计划.md；模型侧的图与协议复现自 train/train_hgt_trans.py。

Top-k：正样本的真激酶在该位点全部负样本激酶中排在前 k 的比例（并列记一半）。

用法（WSL 项目根目录）:
    python3 comparison/compare_with_ksa.py [--ckpt model/xxx.pt]

输出: comparison/metrics.csv、per_sample_predictions.csv、per_kinase_metrics.csv
"""

import argparse
import logging
import os
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (str(PROJECT_ROOT), str(PROJECT_ROOT / 'train')):
    if p not in sys.path:
        sys.path.insert(0, p)

LOG_PATH = str(PROJECT_ROOT / f"logs/compare_ksa_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler(LOG_PATH, mode='a', encoding='utf-8'), logging.StreamHandler()],
)
log = logging.getLogger(__name__)

from train_hgt_trans import (
    DEVICE, GRAPH_PATH, KINASE_FAMILY_FILE, RANDOM_SEED, SPLIT_MODE,
    ESM_KNN_K, ESM_SIM_MIN, NUM_KINASE_GROUPS,
    RETRIEVAL_TOP_M, RETRIEVAL_TAU, RETRIEVAL_SCALE,
    RETRIEVAL_CONF_CENTER, RETRIEVAL_CONF_TEMP,
    load_kinase_family_labels, add_esm_knn_edges, build_family_groups,
    build_retrieval_profile,
)
from data_prep.edge_levels import apply_train_edges, read_edge_levels, split_edges
from model.hgt_transformer import HGTTransformer

DEFAULT_CKPT = 'model/best_joint_model_trans_20261208_165902.pt'
PAPER_ROWS = [
    ('CoPheeKSA 全特征（论文）', 0.952),
    ('PSSM-only（论文）', 0.907),
]
# KL motif 先验（docs/kinase_library_plan.md）：与训练脚本同款注入，
# 旧 checkpoint 没有 kl_gate → 保持初始 0，注入后打分不变，新旧 checkpoint 都能评估
KL_SCORES_PATH = str(PROJECT_ROOT / "origin_data/kinase_library_scores.npy")
STRUCT_PRIOR_PATH = str(PROJECT_ROOT / "origin_data/kinoplex_accessibility.npy")
LAYERS = ('test', 'val', 'train')
WINDOW_AA = 'ACDEFGHIKLMNPQRSTVWY'     # 图上窗口的编码表，0 表示填充或非标准残基
MER_LEN = 15
MIN_CANDS = 3                         # 同位点排序至少需要的负样本激酶数


# ==================== 协议复现与模型加载（与训练脚本一致） ====================

def build_protocol():
    data = torch.load(GRAPH_PATH, map_location=DEVICE, weights_only=False)
    kinase_names = data['kinase'].node_names
    num_kinase, num_site = len(kinase_names), data['site'].x.size(0)
    kinase_labels, num_families = load_kinase_family_labels(kinase_names, KINASE_FAMILY_FILE)

    full_edge_index = data['kinase', 'phosphorylates', 'site'].edge_index
    edge_level, family_members = read_edge_levels(data)
    split = split_edges(full_edge_index, edge_level, num_kinase, RANDOM_SEED, SPLIT_MODE)
    train_edge_index = split['train']

    add_esm_knn_edges(data, ESM_KNN_K, ESM_SIM_MIN)
    _, family_group_map = build_family_groups(data, kinase_labels, num_families, NUM_KINASE_GROUPS, RANDOM_SEED)

    retrieval_kmask = torch.zeros(num_kinase, dtype=torch.bool, device=full_edge_index.device)
    retrieval_kmask[split['train_specific'][0]] = True
    retrieval_log, _, _ = build_retrieval_profile(
        data['kinase'].esm_x, retrieval_kmask.to(DEVICE), train_edge_index, num_site,
        top_m=RETRIEVAL_TOP_M, tau=RETRIEVAL_TAU, scale=RETRIEVAL_SCALE,
        conf_center=RETRIEVAL_CONF_CENTER, conf_temp=RETRIEVAL_CONF_TEMP,
    )

    train_data = data.clone()
    apply_train_edges(train_data, train_edge_index, split['train_level'])

    site_window = getattr(data['site'], 'window', None)
    dims = dict(
        esm_dim=data['kinase'].esm_x.size(1),
        n2v_dim=data['kinase'].n2v_x.size(1),
        site_dim=data['site'].x.size(1),
        num_families=num_families,
        motif_len=int(site_window.size(1)) if site_window is not None else 0,
        num_groups=int(family_group_map.size(1)),
    )
    log.info(f"协议: 训练边 {train_edge_index.size(1)} | motif 窗口 {dims['motif_len']} | 大组 {dims['num_groups']}")
    return train_data, dims, family_group_map, retrieval_log, split


def load_model(ckpt_path, dims, family_group_map, retrieval_log):
    state = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model = HGTTransformer(
        esm_dim=dims['esm_dim'], n2v_dim=dims['n2v_dim'], site_dim=dims['site_dim'],
        num_families=dims['num_families'], hidden_dim=512, num_heads=4,
        num_hgt_layers=2, num_transformer_layers=1, dropout=0.3,
        motif_len=dims['motif_len'],
        num_groups=dims['num_groups'], family_group_map=family_group_map,
    ).to(DEVICE)
    model.retrieval_profile = retrieval_log.to(DEVICE) if retrieval_log is not None else None
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        log.warning(f"load_state_dict 差异: missing={list(missing)[:5]} unexpected={list(unexpected)[:5]}")
    model.eval()
    log.info(f"模型加载: {ckpt_path}")
    return model


def load_kl_profile():
    """读 KL 分数 npy；缺失返回 None（未跑 data_prep/build_kl_profile.py 时按无 KL 评估）。"""
    if not os.path.exists(KL_SCORES_PATH):
        log.warning(f"KL 分数文件不存在，跳过 KL 注入: {KL_SCORES_PATH}")
        return None
    profile = torch.from_numpy(np.load(KL_SCORES_PATH)).float().to(DEVICE)
    log.info(f"KL 先验注入: 形状 {tuple(profile.shape)}，"
             f"覆盖 {int((profile != 0).any(dim=1).sum())} 个激酶行")
    return profile


def load_struct_access():
    """读 KinoPlex 可及性 npy；缺失返回 None（未跑 data_prep/build_struct_prior.py 时按无结构先验评估）。"""
    if not os.path.exists(STRUCT_PRIOR_PATH):
        log.warning(f"结构先验文件不存在，跳过注入: {STRUCT_PRIOR_PATH}")
        return None
    prior = torch.from_numpy(np.load(STRUCT_PRIOR_PATH)).float().to(DEVICE)
    log.info(f"结构先验注入: 形状 {tuple(prior.shape)}，均值 {prior.mean():.4f}")
    return prior


# ==================== CoPheeKSA 数据映射 ====================

def load_kinase_map(path):
    """{CoPheeKSA 激酶名: 图节点名}；model 为空的条目值为 ''（不在图里）。"""
    if not os.path.exists(path):
        log.warning(f"激酶映射文件不存在: {path}，全部按原名处理")
        return {}
    kdf = pd.read_csv(path)
    return {str(k): ('' if pd.isna(m) else str(m)) for k, m in zip(kdf['copheeksa'], kdf['model'])}


def resolve_kinases(names, kinase_to_idx, kinase_map):
    """CoPheeKSA 激酶名 -> 图节点索引；表里没有的按原名。返回 (解析结果, 找不到的名字)。"""
    resolved, dropped = {}, []
    for name in names:
        node = kinase_map.get(name, name)
        if node and node in kinase_to_idx:
            resolved[name] = kinase_to_idx[node]
        else:
            dropped.append(name)
    return resolved, dropped


def window_to_mers(site_window):
    """图上的窗口编码 -> 每个位点中心 15-mer 的字符串；填充位置记为 '_'。"""
    if site_window is None or site_window.size(1) < MER_LEN:
        return None
    center = site_window.size(1) // 2
    codes = site_window[:, center - MER_LEN // 2: center + MER_LEN // 2 + 1].cpu().numpy()
    codes = np.where((codes >= 0) & (codes <= len(WINDOW_AA)), codes, 0)
    table = np.array(['_'] + list(WINDOW_AA))
    return np.array([''.join(row) for row in table[codes]])


def mer15_agrees(mer, ref):
    """CoPheeKSA 的 15-mer 与图上位点的 15-mer 是否相容；只比较双方都是标准残基的位置。"""
    if len(mer) != MER_LEN or ref[MER_LEN // 2] not in WINDOW_AA:
        return True
    if mer[MER_LEN // 2] != ref[MER_LEN // 2]:
        return False
    return all(a == b for a, b in zip(mer, ref) if a in WINDOW_AA and b in WINDOW_AA)


def map_samples(df, label, kinase_resolve, site_to_idx, ensp_pos_to_epsd, site_mers, tag):
    """CoPheeKSA 表 -> 能在图上打分的样本。无法映射的样本只计数。"""
    parts = df['sites'].astype(str).str.split('|')
    res = parts.str.get(2).str.extract(r'([STY])(\d+)')
    d = pd.DataFrame({
        'kinase_raw': df['kinases'].astype(str),
        'substrate_id': parts.str.get(1).str.split('.').str.get(0),
        'site_pos': res[1],
        'site_aa': res[0],
        'mer15': parts.str.get(3).str.strip().str.upper(),
        'label': label,
    })[res[0].notna()]
    d['site_pos'] = d['site_pos'].astype(int)

    rows, stat, checked = [], Counter(), {}
    for r in d.itertuples(index=False):
        kidx = kinase_resolve.get(r.kinase_raw)
        if kidx is None:
            stat['激酶不在图里'] += 1
            continue
        epsd = ensp_pos_to_epsd.get((r.substrate_id, r.site_pos))
        if epsd is None:
            stat['底物无 EPSD 映射'] += 1
            continue
        # 位点名两种写法: EP0000009_S135，以及回退的 EP0000009_135
        site_id = next((s for s in (f"{epsd}_{r.site_aa}{r.site_pos}", f"{epsd}_{r.site_pos}")
                        if s in site_to_idx), None)
        if site_id is None:
            stat['位点不在图里'] += 1
            continue
        sidx = site_to_idx[site_id]
        if site_mers is not None:
            key = (sidx, r.mer15)
            if key not in checked:
                checked[key] = mer15_agrees(r.mer15, site_mers[sidx])
            if not checked[key]:
                stat['15-mer 与图不符'] += 1
                continue
        rows.append((r.kinase_raw, kidx, site_id, sidx, label))
    log.info(f"[{tag}] 原始 {len(df)}，解析成功 {len(d)}，映射成功 {len(rows)}，无法打分 {len(df) - len(rows)}"
             + ('（' + '，'.join(f'{k} {v}' for k, v in stat.items()) + '）' if stat else ''))
    return pd.DataFrame(rows, columns=['kinase_raw', 'kinase_idx', 'site_id', 'site_idx', 'label'])


def score_samples(model, train_data, df, batch_size=4096):
    with torch.no_grad():
        emb = model(train_data)
        k_emb, s_emb = emb['kinase'], emb['site']
        ki = torch.tensor(df['kinase_idx'].to_numpy(), dtype=torch.long, device=DEVICE)
        si = torch.tensor(df['site_idx'].to_numpy(), dtype=torch.long, device=DEVICE)
        preds = [model.predict_interaction(k_emb, s_emb, ki[i:i + batch_size], si[i:i + batch_size])
                 for i in range(0, len(df), batch_size)]
        return torch.cat(preds).cpu().numpy() if preds else np.array([])


# ==================== 指标 ====================

def kinase_layer_table(split):
    """激酶节点索引 -> 'train' / 'val' / 'test'。"""
    layer = {}
    for name in LAYERS:
        for k in np.asarray(split[name + '_k']).ravel():
            layer[int(k)] = name
    return layer


def metrics(pos, neg, neg_by_site):
    row = {'AUROC': np.nan, 'n_pos': len(pos), 'n_neg': len(neg)}
    if len(pos) and len(neg):
        row['AUROC'] = float(roc_auc_score(np.r_[np.ones(len(pos)), np.zeros(len(neg))],
                                           np.r_[pos['pred'].to_numpy(), neg['pred'].to_numpy()]))
    above = []
    for p in pos.itertuples(index=False):
        n = neg_by_site.get(p.site_idx)
        if n is not None and len(n) >= MIN_CANDS:
            above.append((n > p.pred).sum() + 0.5 * (n == p.pred).sum())
    above = np.array(above)
    for k in (1, 5, 10):
        row[f'Top{k}'] = float((above <= k - 1).mean()) if len(above) else np.nan
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=DEFAULT_CKPT)
    ap.add_argument('--data-dir', default='CoPheeKSA')
    ap.add_argument('--mapping', default='origin_data/mapping_ensp_to_epsd.csv')
    ap.add_argument('--kinase-map', default='origin_data/kinase_mapping_final.csv')
    ap.add_argument('--out-dir', default='comparison')
    args = ap.parse_args()
    if not os.path.exists(args.ckpt):
        log.error(f"checkpoint 不存在: {args.ckpt}")
        sys.exit(1)
    log.info(f"日志文件: {LOG_PATH}")

    log.info("步骤1: 复现训练协议并加载模型")
    train_data, dims, family_group_map, retrieval_log, split = build_protocol()
    model = load_model(args.ckpt, dims, family_group_map, retrieval_log)
    model.kl_profile = load_kl_profile()
    model.struct_access = load_struct_access()
    train_edge_set = set(map(tuple, split['train'].cpu().t().tolist()))
    kinase_names = list(train_data['kinase'].node_names)
    kinase_to_idx = {n: i for i, n in enumerate(kinase_names)}
    site_to_idx = {n: i for i, n in enumerate(train_data['site'].node_names)}
    kinase_layer = kinase_layer_table(split)

    log.info("步骤2: 加载 CoPheeKSA 数据并映射到图节点")
    pos_df = pd.read_csv(os.path.join(args.data_dir, 'positive_KSA.csv'), index_col=0)
    neg_df = pd.read_csv(os.path.join(args.data_dir, 'negative_KSA.csv'), index_col=0)
    kinase_map = load_kinase_map(args.kinase_map)
    all_kinases = sorted(set(pos_df['kinases'].astype(str)) | set(neg_df['kinases'].astype(str)))
    kinase_resolve, dropped = resolve_kinases(all_kinases, kinase_to_idx, kinase_map)
    log.info(f"激酶: 共 {len(all_kinases)} 个，图里找到 {len(kinase_resolve)} 个，"
             f"不在图里 {len(dropped)} 个: {dropped}")

    ensp_pos_to_epsd = {}
    if os.path.exists(args.mapping):
        mdf = pd.read_csv(args.mapping)
        ensp_pos_to_epsd = {(str(r.ensp_id), int(r.position)): str(r.epsd_id)
                            for r in mdf.itertuples(index=False) if pd.notna(r.epsd_id)}
        log.info(f"底物映射条目: {len(ensp_pos_to_epsd)}")
    else:
        log.warning(f"底物映射文件不存在: {args.mapping}")
    site_mers = window_to_mers(getattr(train_data['site'], 'window', None))

    pos_map = map_samples(pos_df, 1, kinase_resolve, site_to_idx, ensp_pos_to_epsd, site_mers, '正样本')
    neg_map = map_samples(neg_df, 0, kinase_resolve, site_to_idx, ensp_pos_to_epsd, site_mers, '负样本')
    if pos_map.empty or neg_map.empty:
        log.error("映射成功率过低，检查映射文件")
        sys.exit(1)

    log.info("步骤3: 技术去重、标签冲突与别名重复计数")
    key = ['kinase_idx', 'site_idx', 'label']
    n_raw = {'正样本': len(pos_map), '负样本': len(neg_map)}
    df = pd.concat([pos_map, neg_map], ignore_index=True)
    n_dup = df.duplicated(key).sum()
    df = df.drop_duplicates(key).reset_index(drop=True)
    log.info(f"映射后: 正样本 {n_raw['正样本']}，负样本 {n_raw['负样本']}；"
             f"技术去重去掉 {n_dup} 条（正 {int(pos_map.duplicated(key).sum())}，"
             f"负 {int(neg_map.duplicated(key).sum())}），去重后正 {int((df.label == 1).sum())}，负 {int((df.label == 0).sum())}")

    pairs = df.groupby(['kinase_idx', 'site_idx'])['label'].nunique()
    conflict_pairs = set(pairs[pairs > 1].index)
    df['conflict'] = [k in conflict_pairs for k in zip(df['kinase_idx'], df['site_idx'])]
    log.info(f"标签冲突: {len(conflict_pairs)} 个激酶-位点对，涉及 {int(df.conflict.sum())} 条样本"
             f"（正 {int((df.conflict & (df.label == 1)).sum())}，负 {int((df.conflict & (df.label == 0)).sum())}）")

    # 多个 CoPheeKSA 激酶名落到同一个图节点（如 PDK1/PDPK1）的，记为别名重复
    n_names = df.groupby('kinase_idx')['kinase_raw'].nunique()
    alias_kinases = set(df.loc[df['kinase_idx'].isin(n_names[n_names > 1].index), 'kinase_raw'])
    log.info(f"别名重复: {len(alias_kinases)} 个激酶名与别的名字落到同一图节点: {sorted(alias_kinases)}")

    log.info("步骤4: 打分")
    df['pred'] = score_samples(model, train_data, df)
    df['kinase'] = df['kinase_idx'].map({i: n for i, n in enumerate(kinase_names)})
    df['in_train'] = [(k, s) in train_edge_set for k, s in zip(df['kinase_idx'], df['site_idx'])]
    df['layer'] = df['kinase_idx'].map(lambda i: kinase_layer.get(i, 'none'))
    log.info(f"正样本 {int((df.label == 1).sum())} 条，其中命中训练边 {int((df.in_train & (df.label == 1)).sum())} 条")

    pos, neg = df[df.label == 1], df[df.label == 0]
    neg_by_site = {s: g['pred'].to_numpy() for s, g in neg.groupby('site_idx')}
    unseen = pos[~pos.in_train]

    log.info("步骤5: 指标")
    table = []

    def add(table_name, method, row, note=''):
        table.append({'table': table_name, 'method': method, **row, 'note': note})

    for name, auroc in PAPER_ROWS:
        add('主表', name, {'AUROC': auroc, 'n_pos': '论文口径', 'n_neg': '论文口径'})
    main_rows = {'完整数据': metrics(pos, neg, neg_by_site), '未见正边': metrics(unseen, neg, neg_by_site)}
    for name, row in main_rows.items():
        add('主表', f'HGT+Trans：{name}', row)

    layers = LAYERS + tuple(sorted(set(df['layer']) - set(LAYERS)))
    for proto, p in (('完整数据', pos), ('未见正边', unseen)):
        for layer in layers:
            if (p['layer'] == layer).any():
                add('分层', f'HGT+Trans：{proto} / {layer} 层',
                    metrics(p[p['layer'] == layer], neg[neg['layer'] == layer], neg_by_site))

    for layer, kinase in (('test', 'CDK1'), ('val', 'AKT1'), ('train', 'MAPK1')):
        add('敏感性', f'未见正边：{layer} 层去掉 {kinase} 正样本',
            metrics(unseen[(unseen['layer'] == layer) & (unseen['kinase'] != kinase)],
                    neg[neg['layer'] == layer], neg_by_site))
    keep = ~df['conflict'] & ~df['kinase_raw'].isin(alias_kinases)
    for proto, p in (('完整数据', pos), ('未见正边', unseen)):
        add('敏感性', f'{proto}：排除别名重复和标签冲突样本',
            metrics(p[keep.loc[p.index]], neg[keep.loc[neg.index]], neg_by_site))

    result = pd.DataFrame(table)
    for line in result.to_string(index=False).splitlines():
        log.info(line)

    per_kinase = []
    for _, g in df.groupby('kinase_idx'):
        p_all, n = g[g.label == 1], g[g.label == 0]
        p = p_all[~p_all.in_train]
        per_kinase.append({
            'kinase': g['kinase'].iloc[0], 'layer': g['layer'].iloc[0],
            'n_pos': len(p_all), 'n_pos_train_edge': int(p_all.in_train.sum()),
            'n_pos_unseen': len(p), 'n_neg': len(n),
            'AUROC_full': metrics(p_all, n, {})['AUROC'],
            'AUROC_unseen': metrics(p, n, {})['AUROC'],
        })

    log.info("==== 结论 ====")
    fmt = lambda r: (f"AUROC {r['AUROC']:.4f}，正 {r['n_pos']}，负 {r['n_neg']}，"
                     f"Top1/5/10 {r['Top1']:.3f}/{r['Top5']:.3f}/{r['Top10']:.3f}")
    log.info(f"1. 完整数据: {fmt(main_rows['完整数据'])}")
    log.info(f"2. 未见正边: {fmt(main_rows['未见正边'])}")
    for row in table:
        if row['table'] == '分层' and row['method'].startswith('HGT+Trans：未见正边 / '):
            log.info(f"   {row['method'].split('/')[-1].strip()}: AUROC {row['AUROC']:.4f}，"
                     f"正 {row['n_pos']}，负 {row['n_neg']}")
    diff = main_rows['完整数据']['AUROC'] - 0.952
    log.info(f"3. 完整数据 AUROC 与论文 0.952 相差 {diff:+.3f}，与 PSSM-only 的 0.907 相差 "
             f"{main_rows['完整数据']['AUROC'] - 0.907:+.3f}。论文为 10 次 Monte Carlo 交叉验证的中位 AUROC，"
             f"本表为固定模型在完整数据上的单次评估，评估协议不同，仅作指标对照。")

    os.makedirs(args.out_dir, exist_ok=True)
    result.to_csv(os.path.join(args.out_dir, 'metrics.csv'), index=False)
    pd.DataFrame(per_kinase).to_csv(os.path.join(args.out_dir, 'per_kinase_metrics.csv'), index=False)
    df[['kinase_raw', 'kinase', 'site_id', 'label', 'pred', 'in_train', 'layer']].to_csv(
        os.path.join(args.out_dir, 'per_sample_predictions.csv'), index=False)
    log.info(f"结果已保存: {args.out_dir}/metrics.csv, per_sample_predictions.csv, per_kinase_metrics.csv")


if __name__ == '__main__':
    main()
