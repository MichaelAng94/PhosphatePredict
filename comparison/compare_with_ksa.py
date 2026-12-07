#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
与 CoPheeKSA 独立测试集对比评估。

协议与 train/train_hgt_trans.py（5c69333 基线）完全一致：
同一张图、同款协议构建（cold-start 按激酶划分 + ESM-kNN 相似边 + 家族大组 +
检索谱注入）、同款模型构造（含全局 Transformer 1 层），加载定稿 checkpoint
（默认自动选取最新的 best_joint_model_trans_*.pt）后对 CoPheeKSA 提供的
独立正/负样本打分。

两个报告口径：
  A. 全量   —— 所有成功映射到图节点的样本（CoPheeKSA 的 independent test 口径）
  B. 独立   —— 剔除与我们训练边重叠的正样本（严格未见样本）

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
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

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

# CoPheeKSA 论文报告数字（independent test set 口径），仅用于对照展示
COPHEEKSA_PAPER = {'AUROC': 0.78}


# ==================== 协议复现（与训练脚本 main() 一致） ====================

def build_protocol():
    """复现训练脚本的图快照与协议，返回 (train_data, 模型构造参数, 训练边集合)。"""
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
    return train_data, dims, family_group_map, retrieval_log, train_edge_index.to(DEVICE)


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
                })
    return parsed


def map_copheeksa_to_graph(parsed_data, graph, mapping_file, kinase_map):
    """将 CoPheeKSA 样本映射到图节点索引（激酶名规范化 + ENSP/位点 → EPSD 位点）。"""
    kinase_names = graph['kinase'].node_names
    site_names = graph['site'].node_names
    kinase_to_idx = {n: i for i, n in enumerate(kinase_names)}
    site_to_idx = {n: i for i, n in enumerate(site_names)}
    if not kinase_map:
        kinase_map = {}

    ensp_pos_to_epsd = {}
    if mapping_file and os.path.exists(mapping_file):
        mdf = pd.read_csv(mapping_file)
        for _, row in mdf.iterrows():
            if pd.notna(row['epsd_id']):
                ensp_pos_to_epsd[(str(row['ensp_id']), int(row['position']))] = str(row['epsd_id'])
        log.info(f"底物映射条目: {len(ensp_pos_to_epsd)}")
    else:
        log.warning(f"底物映射文件不存在: {mapping_file}")

    mapped, kinase_miss, site_miss = [], 0, 0
    for item in parsed_data:
        kinase = kinase_map.get(item['kinase'], item['kinase'])
        if kinase not in kinase_to_idx:
            kinase_miss += 1
            continue
        key = (item['substrate_id'], item['site_pos'])
        if key not in ensp_pos_to_epsd:
            site_miss += 1
            continue
        epsd_id = ensp_pos_to_epsd[key]
        site_id = f"{epsd_id}_{item['site_aa']}{item['site_pos']}"   # EP0000009_S135
        if site_id not in site_to_idx:
            site_id_alt = f"{epsd_id}_{item['site_pos']}"           # 回退: 纯数字
            if site_id_alt in site_to_idx:
                site_id = site_id_alt
            else:
                site_miss += 1
                continue
        mapped.append({**item,
                       'kinase_idx': kinase_to_idx[kinase],
                       'site_idx': site_to_idx[site_id],
                       'kinase_name': kinase})
    log.info(f"映射统计: 总样本={len(parsed_data)} 激酶失败={kinase_miss} 底物失败={site_miss} 成功={len(mapped)}")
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


def report(tag, y_true, y_pred, n_train_overlap):
    """输出一个口径的指标。"""
    if len(y_true) == 0 or len(np.unique(y_true)) < 2:
        log.warning(f"[{tag}] 样本不足（n={len(y_true)}），跳过")
        return None
    m = {
        'n': int(len(y_true)),
        'n_pos': int(np.sum(y_true == 1)),
        'train_overlap_pos': int(n_train_overlap),
        'AUROC': roc_auc_score(y_true, y_pred),
        'AUPRC': average_precision_score(y_true, y_pred),
    }
    log.info(f"[{tag}] n={m['n']} (正 {m['n_pos']}, 含训练重叠 {m['train_overlap_pos']}) | "
             f"AUROC={m['AUROC']:.4f}  AUPRC={m['AUPRC']:.4f}")
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--ckpt', default=None, help='checkpoint 路径；缺省自动选最新 best_joint_model_trans_*.pt')
    ap.add_argument('--data-dir', default='CoPheeKSA')
    ap.add_argument('--mapping', default='mapping_ensp_to_epsd.csv')
    ap.add_argument('--kinase-map', default='kinase_mapping_final.csv')
    ap.add_argument('--out-dir', default='copheeksa_comparison')
    args = ap.parse_args()

    ckpt = args.ckpt or sorted(glob.glob('model/best_joint_model_trans_*.pt'))[-1]
    if not ckpt or not os.path.exists(ckpt):
        log.error(f"checkpoint 不存在: {ckpt}（用 --ckpt 指定）")
        sys.exit(1)
    log.info(f"日志文件: {LOG_PATH}")

    # 1. 协议复现 + 模型加载
    log.info("步骤1: 复现训练协议并加载模型")
    train_data, dims, family_group_map, retrieval_log, train_edge_index = build_protocol()
    model = load_model(ckpt, dims, family_group_map, retrieval_log)
    train_edge_set = set(map(tuple, train_edge_index.cpu().t().tolist()))

    # 2. CoPheeKSA 数据
    log.info("步骤2: 加载并解析 CoPheeKSA 数据")
    pos_df = pd.read_csv(os.path.join(args.data_dir, 'positive_KSA.csv'), index_col=0)
    neg_df = pd.read_csv(os.path.join(args.data_dir, 'negative_KSA.csv'), index_col=0)
    pos_parsed = parse_copheeksa_format(pos_df)
    neg_parsed = parse_copheeksa_format(neg_df)
    log.info(f"正样本解析: {len(pos_parsed)}/{len(pos_df)}  负样本解析: {len(neg_parsed)}/{len(neg_df)}")

    # 3. 映射到图节点（零样本模型：无需划分训练/测试，全部作为独立测试样本）
    log.info("步骤3: 映射到图节点")
    kinase_map = {}
    if os.path.exists(args.kinase_map):
        kdf = pd.read_csv(args.kinase_map)
        kinase_map = dict(zip(kdf['copheeksa'], kdf['model']))
        log.info(f"激酶名称映射: {len(kinase_map)} 条")
    else:
        log.warning(f"激酶映射文件不存在: {args.kinase_map}")

    log.info("正样本:")
    pos_mapped = map_copheeksa_to_graph(pos_parsed, train_data, args.mapping, kinase_map)
    log.info("负样本:")
    neg_mapped = map_copheeksa_to_graph(neg_parsed, train_data, args.mapping, kinase_map)
    if not pos_mapped or not neg_mapped:
        log.error("映射成功率过低，检查映射文件")
        sys.exit(1)

    # 4. 打分
    log.info("步骤4: 零样本打分")
    pos_pred = score_samples(model, train_data, pos_mapped)
    neg_pred = score_samples(model, train_data, neg_mapped)

    # 5. 两个口径评估
    log.info("步骤5: 评估")
    pos_overlap = np.array([(d['kinase_idx'], d['site_idx']) in train_edge_set for d in pos_mapped])

    y_all = np.concatenate([np.ones(len(pos_pred)), np.zeros(len(neg_pred))])
    p_all = np.concatenate([pos_pred, neg_pred])
    m_full = report('全量', y_all, p_all, pos_overlap.sum())

    keep = ~pos_overlap
    y_ind = np.concatenate([np.ones(int(keep.sum())), np.zeros(len(neg_pred))])
    p_ind = np.concatenate([pos_pred[keep], neg_pred])
    m_ind = report('独立(剔除训练重叠)', y_ind, p_ind, 0)

    # 6. 对照表与落盘
    rows = [{'method': 'CoPheeKSA (XGBoost, 论文)', 'AUROC': COPHEEKSA_PAPER['AUROC'], 'AUPRC': None,
             'n': None, 'note': 'independent test set'}]
    if m_full:
        rows.append({'method': 'HGT+Trans (ours, 全量)', 'AUROC': round(m_full['AUROC'], 4),
                     'AUPRC': round(m_full['AUPRC'], 4), 'n': m_full['n'],
                     'note': f"训练重叠正样本 {m_full['train_overlap_pos']}"})
    if m_ind:
        rows.append({'method': 'HGT+Trans (ours, 独立)', 'AUROC': round(m_ind['AUROC'], 4),
                     'AUPRC': round(m_ind['AUPRC'], 4), 'n': m_ind['n'], 'note': '剔除训练重叠'})

    log.info("==== 对照表 ====")
    for line in pd.DataFrame(rows).to_string(index=False).splitlines():
        log.info(line)

    os.makedirs(args.out_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(args.out_dir, 'metrics.csv'), index=False)
    # 逐样本明细（供后续分析：分激酶 AP、按家族拆分等）
    detail = pd.DataFrame(
        [dict(kinase=d['kinase_name'], site_idx=d['site_idx'], kinase_idx=d['kinase_idx'],
              label=1, pred=float(p), train_overlap=bool(o))
         for d, p, o in zip(pos_mapped, pos_pred, pos_overlap)] +
        [dict(kinase=d['kinase_name'], site_idx=d['site_idx'], kinase_idx=d['kinase_idx'],
              label=0, pred=float(p), train_overlap=False)
         for d, p in zip(neg_mapped, neg_pred)]
    )
    detail.to_csv(os.path.join(args.out_dir, 'per_sample_predictions.csv'), index=False)
    log.info(f"结果已保存: {args.out_dir}/metrics.csv, per_sample_predictions.csv")


if __name__ == '__main__':
    main()
