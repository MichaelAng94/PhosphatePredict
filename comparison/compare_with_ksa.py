#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
与 CoPheeKSA 的 ground truth 对比评估。

数据: CoPheeKSA/positive_KSA.csv（2353 条正 KSA）、CoPheeKSA/negative_KSA.csv（114,530 条负 KSA）
    即 Jiang et al., Nat Commun 2025, 16:2766 的 Supplementary Data 6（Table S6），与原表逐行一致。
    它是 CoPheeKSA 训练用的完整 ground truth，不是独立测试集:
      正样本 = GPS 5.0 的已知 KSA 与 CoPheeMap 按 15-mer 取交集；
      负样本 = 同一位点换到与已注释激酶不同家族的激酶（位点锚定，约 1:50）。
论文口径（10 次 Monte Carlo 交叉验证，留出 KSA 而不是激酶，测试时正负比 1:10）的中位 AUROC
    （Source Data, Figure 3B）: 只用 PSSM(motif) 0.907，CoPheeKSA 全特征 0.952。
    0.78 是 CoPheeMap（位点对共调控分类器）的数字，不是 CoPheeKSA 的。

模型侧协议与 train/train_hgt_trans.py 一致: 同一张图、同款协议构建（cold-start 按激酶划分 +
ESM-kNN 相似边 + 家族大组 + 检索谱注入）、同款模型构造（含全局 Transformer 1 层），加载定稿
checkpoint（默认自动选取最新的 best_joint_model_trans_*.pt）后打分。

报告口径——样本按其激酶在本项目划分中的归属分层，各层分开算，不再混成一个数:
    test   测试划分激酶: 训练和选模都没用过，唯一干净的冷启动口径
    val    验证划分激酶: 训练没用，但它们的边是早停/选模（val Hits@10）的信号，偏乐观
    train  训练划分激酶中不在训练边里的正样本（已见激酶的新位点）
  * 命中训练边的正样本只计数（记忆），不计入 AUROC
  * 每层的负样本取该层激酶的全部负样本，不做论文的 1:10 抽样
  * 负样本是位点锚定的，所以同时报同位点内排序（真激酶在该位点负样本激酶中的名次）

映射:
  * 激酶（origin_data/kinase_mapping_final.csv）: CoPheeKSA 用 HGNC 现用符号，图节点名也是
    HGNC 现用符号，绝大多数直接用原名；表里只写例外，model 为空表示不在图里，丢弃。
  * 位点（origin_data/mapping_ensp_to_epsd.csv）: ENSP+位置 -> EPSD 位点，再用图上 31-mer 窗口
    核对中心 15-mer（isoform 编号错位的会在这里被拦下），对不上的丢弃。

用法（WSL 项目根目录）:
    python3 comparison/compare_with_ksa.py [--ckpt model/best_joint_model_trans_xxx.pt]

日志保存至 logs/compare_ksa_<时间戳>.log。
"""

import argparse
import glob
import logging
import os
import re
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
    handlers=[
        logging.FileHandler(LOG_PATH, mode='a', encoding='utf-8'),
        logging.StreamHandler(),
    ],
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
from data_prep.edge_levels import (
    apply_train_edges, read_edge_levels, split_edges,
)
from model.hgt_transformer import HGTTransformer

# 论文报告数字（Source Data, Figure 3B）: 10 次 Monte Carlo 交叉验证的中位 AUROC
PAPER_ROWS = [
    ('CoPheeKSA 全特征 (论文)', 0.952, 'XGBoost: CoPheeMap/KMap 嵌入 + 动态特征 + PSSM'),
    ('PSSM only (论文 motif 基线)', 0.907, '同一交叉验证，只用 motif'),
]
WINDOW_AA = 'ACDEFGHIKLMNPQRSTVWY'     # data_prep/add_motif_features.py 的窗口编码: 0 = 填充/非标准残基
MER_LEN = 15
MIN_CANDS = 3                         # 同位点内排序至少要有这么多候选激酶
LAYERS = [
    ('test', '测试划分（冷启动，干净）'),
    ('val', '验证划分（参与选模，偏乐观）'),
    ('train', '训练划分激酶的新位点'),
]


# ==================== 协议复现（与训练脚本 main() 一致） ====================

def build_protocol():
    """复现训练脚本的图快照与协议。

    返回 (train_data, dims, family_group_map, retrieval_log, split, full_edge_index)。
    """
    data = torch.load(GRAPH_PATH, map_location=DEVICE, weights_only=False)
    kinase_names = data['kinase'].node_names
    num_kinase = len(kinase_names)
    num_site = data['site'].x.size(0)
    kinase_labels, num_families = load_kinase_family_labels(kinase_names, KINASE_FAMILY_FILE)

    # cold-start 按激酶划分（含家族层面边 / 自磷酸化边处理，统一在 edge_levels.py）
    full_edge_index = data['kinase', 'phosphorylates', 'site'].edge_index
    edge_level, family_members = read_edge_levels(data)
    split = split_edges(full_edge_index, edge_level, num_kinase, RANDOM_SEED, SPLIT_MODE)
    train_edge_index = split['train']

    # ESM-kNN 相似边 + 家族大组（必须在 clone 前作用于 data）
    add_esm_knn_edges(data, ESM_KNN_K, ESM_SIM_MIN)
    _, family_group_map = build_family_groups(data, kinase_labels, num_families, NUM_KINASE_GROUPS, RANDOM_SEED)

    # R1: 检索谱先验（训练时 gate 冻结为 0，打分不贡献；注入只为与协议完全一致）
    retrieval_kmask = torch.zeros(num_kinase, dtype=torch.bool, device=full_edge_index.device)
    retrieval_kmask[split['train_specific'][0]] = True
    retrieval_log, _, _ = build_retrieval_profile(
        data['kinase'].esm_x, retrieval_kmask.to(DEVICE), train_edge_index, num_site,
        top_m=RETRIEVAL_TOP_M, tau=RETRIEVAL_TAU, scale=RETRIEVAL_SCALE,
        conf_center=RETRIEVAL_CONF_CENTER, conf_temp=RETRIEVAL_CONF_TEMP,
    )

    # 训练图快照
    train_data = data.clone()
    apply_train_edges(train_data, train_edge_index, split['train_level'])

    site_window = getattr(data['site'], 'window', None)
    motif_len = int(site_window.size(1)) if site_window is not None else 0
    dims = dict(
        esm_dim=data['kinase'].esm_x.size(1),
        n2v_dim=data['kinase'].n2v_x.size(1),
        site_dim=data['site'].x.size(1),
        num_families=num_families,
        motif_len=motif_len,
        num_groups=int(family_group_map.size(1)),
    )
    log.info(f"协议: 训练激酶边 {train_edge_index.size(1)} | motif 窗口 {motif_len} | "
             f"大组 {dims['num_groups']} | 检索谱已注入（gate 冻结 0）")
    return train_data, dims, family_group_map, retrieval_log, split, full_edge_index.to(DEVICE)


def load_model(ckpt_path, dims, family_group_map, retrieval_log):
    """按训练脚本同款构造加载 checkpoint。"""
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
    log.info(f"模型加载: {os.path.basename(ckpt_path)}")
    return model


# ==================== CoPheeKSA 数据解析与映射 ====================

def parse_copheeksa_format(df):
    """解析 CoPheeKSA 数据格式: sites 列 = ENSG|ENSP|S337|序列"""
    parsed = []
    for _, row in df.iterrows():
        parts = str(row['sites']).split('|')
        if len(parts) >= 4:
            match = re.search(r'([STY])(\d+)', parts[2])
            if match:
                parsed.append({
                    'substrate_id': parts[1].split('.')[0],
                    'site_pos': int(match.group(2)),
                    'site_aa': match.group(1),
                    'kinase': str(row['kinases']),
                    'mer15': parts[3].strip().upper(),
                })
    return parsed


def load_kinase_map(path):
    """读激酶名映射表 -> {CoPheeKSA 名: 图节点名}；model 为空的条目值为 ''（不在图里，丢弃）。"""
    if not os.path.exists(path):
        log.warning(f"激酶映射文件不存在: {path}，全部按原名处理")
        return {}
    kdf = pd.read_csv(path)
    return {str(k): ('' if pd.isna(m) else str(m)) for k, m in zip(kdf['copheeksa'], kdf['model'])}


def resolve_kinases(names, kinase_to_idx, kinase_map):
    """CoPheeKSA 激酶名 -> 图节点索引。表里有非空 model 的用表，表里为空的丢弃，表里没有的按原名。"""
    resolved, dropped = {}, []
    for name in names:
        node = kinase_map.get(name, name)
        if node and node in kinase_to_idx:
            resolved[name] = kinase_to_idx[node]
        else:
            dropped.append(name)
    return resolved, dropped


def window_to_mers(site_window):
    """图上的窗口编码 [num_site, L] -> 中心 15-mer 字符串数组，填充/非标准残基记为 '_'。

    没有 window 属性时返回 None（此时跳过 15-mer 校验）。"""
    if site_window is None or site_window.size(1) < MER_LEN:
        return None
    center = site_window.size(1) // 2
    codes = site_window[:, center - MER_LEN // 2: center + MER_LEN // 2 + 1].cpu().numpy()
    codes = np.where((codes >= 0) & (codes <= len(WINDOW_AA)), codes, 0)
    table = np.array(['_'] + list(WINDOW_AA))
    return np.array([''.join(row) for row in table[codes]])


def mer15_agrees(mer, ref):
    """CoPheeKSA 的 15-mer 与图上位点的 15-mer 是否相容，返回 (是否可核对, 是否一致)。

    只比较双方都是标准残基的位置；图上中心是填充（窗口缺失）时视为不可核对。"""
    if len(mer) != MER_LEN or ref[MER_LEN // 2] not in WINDOW_AA:
        return False, True
    if mer[MER_LEN // 2] != ref[MER_LEN // 2]:
        return True, False
    same = all(a == b for a, b in zip(mer, ref) if a in WINDOW_AA and b in WINDOW_AA)
    return True, same


def map_copheeksa_to_graph(parsed, graph, kinase_resolve, ensp_pos_to_epsd, site_mers, tag):
    """将 CoPheeKSA 样本映射到图节点索引（ENSP/位点 -> EPSD 位点），返回成功映射的样本列表。

    kinase_resolve: {CoPheeKSA 激酶名: 图节点 idx}；site_mers 为 None 时不做 15-mer 校验。
    """
    kinase_names = list(graph['kinase'].node_names)
    site_to_idx = {n: i for i, n in enumerate(graph['site'].node_names)}
    mapped, stat, mer_checked = [], Counter(), {}
    for item in parsed:
        kinase_idx = kinase_resolve.get(item['kinase'])
        if kinase_idx is None:
            stat['激酶不在图里'] += 1
            continue
        key = (item['substrate_id'], item['site_pos'])
        if key not in ensp_pos_to_epsd:
            stat['底物无 EPSD 映射'] += 1
            continue
        epsd_id = ensp_pos_to_epsd[key]
        site_id = f"{epsd_id}_{item['site_aa']}{item['site_pos']}"   # EP0000009_S135
        if site_id not in site_to_idx:
            site_id_alt = f"{epsd_id}_{item['site_pos']}"           # 回退: 纯数字
            if site_id_alt in site_to_idx:
                site_id = site_id_alt
            else:
                stat['位点不在图里'] += 1
                continue
        site_idx = site_to_idx[site_id]
        if site_mers is not None:
            mer_key = (site_idx, item['mer15'])
            if mer_key not in mer_checked:
                mer_checked[mer_key] = mer15_agrees(item['mer15'], site_mers[site_idx])
            checked, agrees = mer_checked[mer_key]
            if checked and not agrees:
                stat['15-mer 与图不符（丢弃）'] += 1
                continue
            stat['15-mer 核对一致' if checked else '15-mer 无法核对（保留）'] += 1
        mapped.append({**item,
                       'kinase_idx': kinase_idx,
                       'site_idx': site_idx,
                       'site_id': site_id,
                       'kinase_name': kinase_names[kinase_idx]})
    log.info(f"[{tag}] 总样本={len(parsed)} 成功={len(mapped)} | "
             + ' '.join(f"{k}={v}" for k, v in stat.items()))
    return mapped


def score_samples(model, train_data, samples, batch_size=4096):
    """零样本打分：一次前向得到嵌入，分批计算交互分。"""
    with torch.no_grad():
        emb = model(train_data)
        k_emb, s_emb = emb['kinase'], emb['site']
        preds = []
        for i in range(0, len(samples), batch_size):
            batch = samples[i:i + batch_size]
            ki = torch.tensor([d['kinase_idx'] for d in batch], dtype=torch.long, device=DEVICE)
            si = torch.tensor([d['site_idx'] for d in batch], dtype=torch.long, device=DEVICE)
            preds.append(model.predict_interaction(k_emb, s_emb, ki, si).cpu().numpy())
    return np.concatenate(preds) if preds else np.array([])


# ==================== 指标 ====================

def kinase_layer_table(split):
    """激酶节点 idx -> 'train' / 'val' / 'test'（本项目划分）。"""
    layer = {}
    for name in ('train', 'val', 'test'):
        for k in np.asarray(split[name + '_k']).ravel():
            layer[int(k)] = name
    return layer


def within_site_ranks(pos, neg_pred_by_site):
    """同位点内排序：每个正样本的真激酶得分在该位点全部负样本激酶中的分位。

    pos: [(site_idx, pred)]；分位 = 严格低于它的比例 + 0.5 * 并列比例。
    返回 [(分位, 候选数)]，候选数不足 MIN_CANDS 的跳过。"""
    ranks = []
    for site_idx, pred in pos:
        neg = neg_pred_by_site.get(site_idx)
        if neg is None or len(neg) < MIN_CANDS:
            continue
        ranks.append(((neg < pred).mean() + 0.5 * (neg == pred).mean(), len(neg)))
    return ranks


def within_site_summary(ranks):
    """把分位列表汇总成平均分位与前 k 比例（前 k 只在候选数 >= k 的样本上算）。"""
    out = {}
    if not ranks:
        return out
    pct = np.array([r[0] for r in ranks])
    n = np.array([r[1] for r in ranks])
    out['n_rank'] = len(ranks)
    out['mean_pct'] = float(pct.mean())
    for k in (1, 5, 10):
        mask = n >= k
        out[f'top{k}'] = float(np.mean(pct[mask] >= 1 - (k - 1) / n[mask])) if mask.any() else None
    return out


def score_metrics(pos, neg, neg_pred_by_site):
    """一组已剔除训练边的正样本对一组负样本的指标。"""
    row = {'n_pos': len(pos), 'n_kinase': len({d['kinase_idx'] for d in pos}), 'n_neg': len(neg)}
    if len(pos) >= 2 and len(neg) >= 2:
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        p = np.r_[[d['pred'] for d in pos], [d['pred'] for d in neg]]
        row['AUROC'] = float(roc_auc_score(y, p))
    row.update(within_site_summary(within_site_ranks([(d['site_idx'], d['pred']) for d in pos],
                                                     neg_pred_by_site)))
    return row


def log_metrics(tag, row):
    """输出一组的指标。"""
    auroc = f"{row['AUROC']:.4f}" if 'AUROC' in row else 'NA'
    log.info(f"[{tag}] 未见正样本 {row['n_pos']}（{row['n_kinase']} 个激酶）| "
             f"负样本 {row['n_neg']} | AUROC={auroc}")
    if row.get('n_rank'):
        parts = [f"平均分位 {row['mean_pct']:.3f}"]
        parts += [f"前{k} {row[f'top{k}']:.3f}" for k in (1, 5, 10) if row.get(f'top{k}') is not None]
        log.info("    同位点排序: " + ' | '.join(parts))


def to_csv_row(method, row, note=''):
    """指标 dict -> 对照表的一行（同位点前 k 比例改名为 *_in_site，与其他列区分）。"""
    out = {'method': method, 'AUROC': None, 'n_pos': None, 'n_kinase': None, 'n_neg': None,
           'top1_in_site': None, 'top5_in_site': None, 'top10_in_site': None, 'note': note}
    for k in ('AUROC', 'n_pos', 'n_kinase', 'n_neg'):
        if k in row:
            out[k] = round(row[k], 4) if k == 'AUROC' else row[k]
    for k in (1, 5, 10):
        if row.get(f'top{k}') is not None:
            out[f'top{k}_in_site'] = round(row[f'top{k}'], 4)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', default=None, help='checkpoint 路径；缺省自动选最新 best_joint_model_trans_*.pt')
    ap.add_argument('--data-dir', default='CoPheeKSA')
    ap.add_argument('--mapping', default='origin_data/mapping_ensp_to_epsd.csv')
    ap.add_argument('--kinase-map', default='origin_data/kinase_mapping_final.csv')
    ap.add_argument('--out-dir', default='comparison')
    args = ap.parse_args()

    ckpt = args.ckpt or sorted(glob.glob('model/best_joint_model_trans_*.pt'))[-1]
    if not ckpt or not os.path.exists(ckpt):
        log.error(f"checkpoint 不存在: {ckpt}（用 --ckpt 指定）")
        sys.exit(1)
    log.info(f"日志文件: {LOG_PATH}")

    # 1. 协议复现 + 模型加载
    log.info("步骤1: 复现训练协议并加载模型")
    train_data, dims, family_group_map, retrieval_log, split, full_edge_index = build_protocol()
    model = load_model(ckpt, dims, family_group_map, retrieval_log)
    train_edge_set = set(map(tuple, split['train'].cpu().t().tolist()))
    full_edge_set = set(map(tuple, full_edge_index.cpu().t().tolist()))
    kinase_layer = kinase_layer_table(split)

    # 2. CoPheeKSA 数据
    log.info("步骤2: 加载并解析 CoPheeKSA 数据")
    pos_df = pd.read_csv(os.path.join(args.data_dir, 'positive_KSA.csv'), index_col=0)
    neg_df = pd.read_csv(os.path.join(args.data_dir, 'negative_KSA.csv'), index_col=0)
    pos_parsed = parse_copheeksa_format(pos_df)
    neg_parsed = parse_copheeksa_format(neg_df)
    log.info(f"正样本解析: {len(pos_parsed)}/{len(pos_df)}  负样本解析: {len(neg_parsed)}/{len(neg_df)}")

    # 3. 映射到图节点
    log.info("步骤3: 映射到图节点")
    kinase_map = load_kinase_map(args.kinase_map)
    log.info(f"激酶名称映射: {len(kinase_map)} 条（{args.kinase_map}）")
    kinase_to_idx = {n: i for i, n in enumerate(train_data['kinase'].node_names)}
    all_kinases = sorted({d['kinase'] for d in pos_parsed} | {d['kinase'] for d in neg_parsed})
    kinase_resolve, dropped = resolve_kinases(all_kinases, kinase_to_idx, kinase_map)
    n_pos_dropped = sum(1 for d in pos_parsed if d['kinase'] in dropped)
    log.info(f"激酶解析: 共 {len(all_kinases)} 个，图里找到 {len(kinase_resolve)} 个，"
             f"丢弃 {len(dropped)} 个（涉及正样本 {n_pos_dropped}）: {dropped}")

    ensp_pos_to_epsd = {}
    if os.path.exists(args.mapping):
        mdf = pd.read_csv(args.mapping)
        for _, row in mdf.iterrows():
            if pd.notna(row['epsd_id']):
                ensp_pos_to_epsd[(str(row['ensp_id']), int(row['position']))] = str(row['epsd_id'])
        log.info(f"底物映射条目: {len(ensp_pos_to_epsd)}")
    else:
        log.warning(f"底物映射文件不存在: {args.mapping}")

    site_mers = window_to_mers(getattr(train_data['site'], 'window', None))
    if site_mers is None:
        log.info("图上没有位点窗口，跳过 15-mer 校验")
    log.info("正样本:")
    pos_mapped = map_copheeksa_to_graph(pos_parsed, train_data, kinase_resolve, ensp_pos_to_epsd, site_mers, '正样本')
    log.info("负样本:")
    neg_mapped = map_copheeksa_to_graph(neg_parsed, train_data, kinase_resolve, ensp_pos_to_epsd, site_mers, '负样本')
    if not pos_mapped or not neg_mapped:
        log.error("映射成功率过低，检查映射文件")
        sys.exit(1)

    # 4. 打分
    log.info("步骤4: 零样本打分")
    pos_pred = score_samples(model, train_data, pos_mapped)
    neg_pred = score_samples(model, train_data, neg_mapped)
    pos = [dict(d, pred=float(p)) for d, p in zip(pos_mapped, pos_pred)]
    neg = [dict(d, pred=float(p)) for d, p in zip(neg_mapped, neg_pred)]

    # 5. 分层评估：训练边只计数，其余按激酶归属分层
    log.info("步骤5: 评估")
    pos_train = [d for d in pos if (d['kinase_idx'], d['site_idx']) in train_edge_set]
    pos_unseen = [d for d in pos if (d['kinase_idx'], d['site_idx']) not in train_edge_set]
    log.info(f"正样本 {len(pos)} 条: 命中训练边（记忆）{len(pos_train)}，未见 {len(pos_unseen)}")
    memo = score_metrics(pos_train, neg, {})
    log.info(f"训练边正样本 vs 全部负样本: AUROC={memo.get('AUROC', float('nan')):.4f}，"
             f"得分均值 {np.mean([d['pred'] for d in pos_train]):.4f}" if pos_train else "没有命中训练边的正样本")

    neg_pred_by_site = {}
    for d in neg:
        neg_pred_by_site.setdefault(d['site_idx'], []).append(d['pred'])
    neg_pred_by_site = {s: np.array(v) for s, v in neg_pred_by_site.items()}

    rows = [to_csv_row(name, {'AUROC': auroc}, note) for name, auroc, note in PAPER_ROWS]
    for layer, desc in LAYERS:
        p_l = [d for d in pos_unseen if kinase_layer.get(d['kinase_idx']) == layer]
        n_l = [d for d in neg if kinase_layer.get(d['kinase_idx']) == layer]
        tag = f"{layer} {desc}"
        if not p_l:
            log.info(f"[{tag}] 没有可用的未见正样本，跳过")
            continue
        row = score_metrics(p_l, n_l, neg_pred_by_site)
        log_metrics(tag, row)
        top = Counter(d['kinase_name'] for d in p_l).most_common(3)
        log.info("    正样本最多的激酶: " + ', '.join(f"{k} {c}" for k, c in top))
        rows.append(to_csv_row(f"HGT+Trans (ours, {layer} 层)", row, desc))
        if row['n_kinase'] > 1:
            dominant = top[0][0]
            row_wo = score_metrics([d for d in p_l if d['kinase_name'] != dominant], n_l, neg_pred_by_site)
            log_metrics(f"    去掉 {dominant}", row_wo)
            rows.append(to_csv_row(f"HGT+Trans (ours, {layer} 层去掉 {dominant})", row_wo))
    rest = [d for d in pos_unseen if kinase_layer.get(d['kinase_idx']) not in {l for l, _ in LAYERS}]
    if rest:
        row = score_metrics(rest, neg, neg_pred_by_site)
        log_metrics("不在任何划分里的激酶", row)
        rows.append(to_csv_row("HGT+Trans (ours, 未划分激酶)", row))
    pooled = score_metrics(pos_unseen, neg, neg_pred_by_site)
    log_metrics("三层合并（仅供参考，各层分数尺度不同）", pooled)
    rows.append(to_csv_row("HGT+Trans (ours, 三层合并)", pooled, "仅供参考，各层分数尺度不同"))

    log.info("==== 对照表 ====")
    table = pd.DataFrame(rows)
    for line in table.to_string(index=False).splitlines():
        log.info(line)

    # 6. 落盘
    os.makedirs(args.out_dir, exist_ok=True)
    table.to_csv(os.path.join(args.out_dir, 'metrics.csv'), index=False)
    # 逐样本明细
    detail = pd.DataFrame(
        [dict(copheeksa=d['kinase'], kinase=d['kinase_name'], site=d['site_id'],
              kinase_idx=d['kinase_idx'], site_idx=d['site_idx'], label=1, pred=d['pred'],
              in_train=(d['kinase_idx'], d['site_idx']) in train_edge_set,
              in_full_graph=(d['kinase_idx'], d['site_idx']) in full_edge_set,
              layer=kinase_layer.get(d['kinase_idx'], 'none'))
         for d in pos] +
        [dict(copheeksa=d['kinase'], kinase=d['kinase_name'], site=d['site_id'],
              kinase_idx=d['kinase_idx'], site_idx=d['site_idx'], label=0, pred=d['pred'],
              in_train=(d['kinase_idx'], d['site_idx']) in train_edge_set,
              in_full_graph=(d['kinase_idx'], d['site_idx']) in full_edge_set,
              layer=kinase_layer.get(d['kinase_idx'], 'none'))
         for d in neg]
    )
    detail.to_csv(os.path.join(args.out_dir, 'per_sample_predictions.csv'), index=False)
    # 逐激酶明细（未见正样本 >= 5 且负样本 >= 10 才给 AUROC）
    neg_by_kinase = {}
    for d in neg:
        neg_by_kinase.setdefault(d['kinase_idx'], []).append(d['pred'])
    per_kinase = []
    for kidx, name in sorted({(d['kinase_idx'], d['kinase_name']) for d in pos}):
        p_k = [d for d in pos_unseen if d['kinase_idx'] == kidx]
        n_k = neg_by_kinase.get(kidx, [])
        item = dict(kinase=name, layer=kinase_layer.get(kidx, 'none'), n_pos_unseen=len(p_k),
                    n_pos_train_edge=sum(1 for d in pos_train if d['kinase_idx'] == kidx), n_neg=len(n_k))
        if len(p_k) >= 5 and len(n_k) >= 10:
            y = np.r_[np.ones(len(p_k)), np.zeros(len(n_k))]
            item['AUROC'] = float(roc_auc_score(y, np.r_[[d['pred'] for d in p_k], n_k]))
        per_kinase.append(item)
    pd.DataFrame(per_kinase).to_csv(os.path.join(args.out_dir, 'per_kinase_metrics.csv'), index=False)
    log.info(f"结果已保存: {args.out_dir}/metrics.csv, per_sample_predictions.csv, per_kinase_metrics.csv")


if __name__ == '__main__':
    main()
