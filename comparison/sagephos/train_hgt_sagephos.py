#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
严格 Inductive 的 SAGEPhos 协议重训（docs/sagephos_plan.md 的 P2）。

对照 SAGEPhos（arXiv:2502.07384）三场景，在主管线同一套图与特征上重训一个
inductive 模型（一次训练，三个评估场景共用同一 checkpoint）：
  warm            训练激酶 × 训练底物中随机留出的 10% 边（节点都见过，边是新的）
  cold_kinase     测试边的激酶在训练边中未出现（复用主管线 seed=42 cold-start 划分）
  cold_substrate  测试边的底物蛋白在训练中未出现（EPSD 蛋白 70/15/15 划分的 test 侧）

要点：
  * 图/特征/模型构造全复用主管线：joint_hetero_graph_motif.pt + add_esm_knn_edges
    （similar_to 边）+ 家族大组映射 + build_optimizer（门控独立学习率组）；
  * 训练边 = (训练激酶 × 训练底物) 的 level-0 特定激酶边；验证 = 训练激酶 × 验证底物，
    早停与阈值校准都在验证集上（不在测试集上选模）；
  * 全部 level-0 边都有归属、不弃用：验证划分激酶的边与测试划分激酶的边同属未见激酶，
    一起计入 cold_kinase（并额外单列 test 激酶 / val 激酶两个子集指标）；
  * 负样本对齐 SAGEPhos 来源(1)：同一底物位点换成其他激酶，1:1，训练负样本每轮
    重采样，排除全部已知真边（含家族层面边按成员展开）；
  * 指标四项对齐论文：Acc / AUROC / AUPRC / FPR，阈值用验证集 best-F1 校准值。

用法（WSL 项目根目录）:
    python3 comparison/sagephos/train_hgt_sagephos.py [--epochs 1000]

日志: logs/train_sagephos_<时间戳>.log
输出: model/best_sagephos_inductive.pt + comparison/sagephos/sagephos_inductive_metrics.json
"""

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split

SAGEPHOS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SAGEPHOS_DIR.parents[1]
for p in (str(PROJECT_ROOT), str(PROJECT_ROOT / 'train')):
    if p not in sys.path:
        sys.path.insert(0, p)

LOG_PATH = str(PROJECT_ROOT / f"logs/train_sagephos_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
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
    DEVICE, GRAPH_PATH, KINASE_FAMILY_FILE, RANDOM_SEED,
    LEARNING_RATE, GATE_LR, LAMBDA_FAMILY, ESM_KNN_K, ESM_SIM_MIN, NUM_KINASE_GROUPS,
    load_kinase_family_labels, add_esm_knn_edges, build_family_groups, build_optimizer,
)
from data_prep.edge_levels import read_edge_levels, split_edges, apply_train_edges
from model.hgt_transformer import HGTTransformer

CKPT_OUT = str(PROJECT_ROOT / 'model/best_sagephos_inductive.pt')
METRICS_OUT = str(SAGEPHOS_DIR / 'sagephos_inductive_metrics.json')

HIDDEN_DIM, NUM_HEADS, NUM_HGT_LAYERS, NUM_TRANSFORMER_LAYERS, DROPOUT = 512, 4, 2, 1, 0.3
WEIGHT_DECAY = 1e-5
EVAL_EVERY, PATIENCE = 5, 12
WARM_HOLDOUT = 0.1           # (训练激酶 × 训练底物) 边中留作 warm 测试的比例
VAL_THRESHOLD_GRID = np.arange(0.05, 0.95, 0.01)


# ==================== 划分与场景 ====================

def build_splits(data):
    """激酶划分复用主管线（edge_levels.split_edges, seed=42, mode=kinase）；
    底物划分按 EPSD 蛋白 70/15/15（划分空间 = 训练激酶边涉及的蛋白，
    只与 val/test 激酶相连的蛋白跟随其激酶的划分）。"""
    kinase_names = list(data['kinase'].node_names)
    num_kinase = len(kinase_names)
    full_edge_index = data['kinase', 'phosphorylates', 'site'].edge_index
    edge_level, _ = read_edge_levels(data)

    split = split_edges(full_edge_index, edge_level, num_kinase, RANDOM_SEED, 'kinase')
    log.info(f"激酶划分（主管线 seed={RANDOM_SEED}）: train {len(split['train_k'])} / "
             f"val {len(split['val_k'])} / test {len(split['test_k'])}")
    return split, full_edge_index, edge_level


def substrate_split_of(full_edge_index, split, site_names):
    epsd_of_site = [str(s).split('_')[0] for s in site_names]
    k_layer = {}
    for name in ('train', 'val', 'test'):
        for k in np.asarray(split[name + '_k']).ravel():
            k_layer[int(k)] = name

    proteins = sorted({epsd_of_site[s] for k, s in full_edge_index.t().tolist()
                       if k_layer.get(int(k)) == 'train'})
    tr_p, tmp_p = train_test_split(proteins, test_size=0.3, random_state=RANDOM_SEED)
    vl_p, te_p = train_test_split(tmp_p, test_size=0.5, random_state=RANDOM_SEED)
    sub = {p: 'train' for p in tr_p}
    sub.update({p: 'val' for p in vl_p})
    sub.update({p: 'test' for p in te_p})
    for k, s in full_edge_index.t().tolist():
        p = epsd_of_site[s]
        if p not in sub:
            sub[p] = k_layer.get(int(k), 'train')
    log.info(f"底物划分: train {len(tr_p)} / val {len(vl_p)} / test {len(te_p)} 蛋白"
             f"（划分空间 {len(proteins)}）")
    return sub, epsd_of_site


def scenario_edges(full_edge_index, edge_level, split, sub, epsd_of_site):
    """level-0 边按三场景 + 验证切分，全部 level-0 边都有归属，不再弃用。

    train_pool:  训练激酶 × 训练底物，其中 WARM_HOLDOUT 比例随机留作 warm 测试；
    val:         训练激酶 × 验证底物（早停与阈值校准，不参与任何测试场景）；
    cold_k_test: 测试划分激酶的全部边；
    cold_k_val:  验证划分激酶的全部边（同属训练中未出现的激酶）；
    cold_s:      训练激酶 × 测试底物。
    未见激酶优先：激酶属于 val/test 划分的边一律计入 cold_kinase，避免与 cold_substrate 交叉混入。"""
    k_layer = {}
    for name in ('train', 'val', 'test'):
        for k in np.asarray(split[name + '_k']).ravel():
            k_layer[int(k)] = name

    lv = edge_level if edge_level is not None else torch.zeros(full_edge_index.size(1), dtype=torch.long)
    train_pool, val, cold_k_test, cold_k_val, cold_s = [], [], [], [], []
    for k, s, l in zip(full_edge_index[0].tolist(), full_edge_index[1].tolist(), lv.tolist()):
        if l != 0:
            continue
        k = int(k)
        kl = k_layer.get(k, 'train')
        sl = sub.get(epsd_of_site[s], 'train')
        if kl == 'test':
            cold_k_test.append((k, s))
        elif kl == 'val':
            cold_k_val.append((k, s))
        elif sl == 'test':
            cold_s.append((k, s))
        elif sl == 'train':
            train_pool.append((k, s))
        else:
            val.append((k, s))

    rng = np.random.RandomState(RANDOM_SEED)
    perm = rng.permutation(len(train_pool))
    n_warm = max(1, int(len(train_pool) * WARM_HOLDOUT))
    warm = [train_pool[i] for i in perm[:n_warm]]
    train = [train_pool[i] for i in perm[n_warm:]]
    log.info(f"level-0 边 {int((lv == 0).sum())} 全部归属: 训练 {len(train)} | warm 测试 {len(warm)} | "
             f"val {len(val)} | cold-kinase {len(cold_k_test)}(test 激酶) + "
             f"{len(cold_k_val)}(val 激酶) | cold-substrate {len(cold_s)}")
    return train, warm, val, cold_k_test, cold_k_val, cold_s


# ==================== 负样本（SAGEPhos 来源(1)：同位点换激酶，1:1） ====================

def build_negatives(pos_edges, num_kinase, per_site_kinases, true_edges, seed, scope=None):
    """对每条正边 (k, s)：负样本 = 同一位点换成其他激酶，排除全部已知真边。1:1。
    scope 给出候选激酶集合（None 为全部激酶），用于「负样本只从同一激酶层抽」的同源口径。"""
    rng = np.random.RandomState(seed)
    pool = range(num_kinase) if scope is None else scope
    negs, n_short = [], 0
    for k, s in pos_edges:
        banned = per_site_kinases.get(s, set()) | {k}
        cands = [kk for kk in pool if (kk, s) not in true_edges and kk not in banned]
        if not cands:
            n_short += 1
            continue
        negs.append((int(rng.choice(cands)), s))
    if n_short:
        log.warning(f"{n_short} 条正边找不到负候选（位点被过多激酶注释）")
    return negs


# ==================== 评估 ====================

def score_edges(model, graph, edges):
    if not edges:
        return np.array([])
    model.eval()
    with torch.no_grad():
        emb = model(graph)
        ki = torch.tensor([e[0] for e in edges], dtype=torch.long, device=DEVICE)
        si = torch.tensor([e[1] for e in edges], dtype=torch.long, device=DEVICE)
        return model.predict_interaction(emb['kinase'], emb['site'], ki, si).cpu().numpy()


def eval_scenario(model, graph, pos, neg, threshold):
    sp, sn = score_edges(model, graph, pos), score_edges(model, graph, neg)
    y = np.r_[np.ones(len(sp)), np.zeros(len(sn))]
    s = np.r_[sp, sn]
    yp = (s > threshold).astype(int)
    return {
        'Acc': float((yp == y).mean()),
        'AUROC': float(roc_auc_score(y, s)) if len(set(y)) > 1 else float('nan'),
        'AUPRC': float(average_precision_score(y, s)) if len(set(y)) > 1 else float('nan'),
        'FPR': float(yp[y == 0].mean()) if (y == 0).any() else float('nan'),
        'n_pos': int((y == 1).sum()), 'n_neg': int((y == 0).sum()),
    }


def calibrate_threshold(y, s):
    """验证集上 best-F1 扫描出的阈值。"""
    best_f1, best_thr = -1.0, 0.5
    for thr in VAL_THRESHOLD_GRID:
        pred = (s > thr).astype(int)
        tp = ((pred == 1) & (y == 1)).sum()
        prec = tp / max((pred == 1).sum(), 1)
        rec = tp / max((y == 1).sum(), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        if f1 > best_f1:
            best_f1, best_thr = f1, float(thr)
    return best_thr


# ==================== 主流程 ====================

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--epochs', type=int, default=1000)
    args = ap.parse_args()
    log.info(f"日志文件: {LOG_PATH}")

    torch.manual_seed(RANDOM_SEED)
    data = torch.load(GRAPH_PATH, map_location=DEVICE, weights_only=False)
    kinase_names = list(data['kinase'].node_names)
    site_names = list(data['site'].node_names)
    num_kinase, num_site = len(kinase_names), len(site_names)

    split, full_edge_index, edge_level = build_splits(data)
    sub, epsd_of_site = substrate_split_of(full_edge_index, split, site_names)
    train_edges, warm, val, cold_k_test, cold_k_val, cold_s = scenario_edges(
        full_edge_index, edge_level, split, sub, epsd_of_site)

    # 全量真边（负样本保护）：特定激酶边 + 家族层面边按成员展开
    family_members = getattr(data['kinase'], 'family_members', None)
    lv = edge_level if edge_level is not None else torch.zeros(full_edge_index.size(1), dtype=torch.long)
    true_edges, per_site_kinases = set(), {}
    for k, s, l in zip(full_edge_index[0].tolist(), full_edge_index[1].tolist(), lv.tolist()):
        k, s = int(k), int(s)
        true_edges.add((k, s))
        per_site_kinases.setdefault(s, set()).add(k)
        if l == 1 and family_members is not None and family_members[k]:
            for m in family_members[k]:
                true_edges.add((int(m), s))
                per_site_kinases[s].add(int(m))

    val_neg = build_negatives(val, num_kinase, per_site_kinases, true_edges, RANDOM_SEED)
    neg_kt = build_negatives(cold_k_test, num_kinase, per_site_kinases, true_edges, RANDOM_SEED)
    neg_kv = build_negatives(cold_k_val, num_kinase, per_site_kinases, true_edges, RANDOM_SEED)

    k_layer = {}
    for name in ('train', 'val', 'test'):
        for k in np.asarray(split[name + '_k']).ravel():
            k_layer[int(k)] = name
    test_k = sorted(k for k, v in k_layer.items() if v == 'test')
    val_k = sorted(k for k, v in k_layer.items() if v == 'val')
    neg_kt_same = build_negatives(cold_k_test, num_kinase, per_site_kinases, true_edges,
                                  RANDOM_SEED, scope=test_k)
    neg_kv_same = build_negatives(cold_k_val, num_kinase, per_site_kinases, true_edges,
                                  RANDOM_SEED, scope=val_k)
    log.info(f"同层负样本候选池: test 激酶 {len(test_k)} 个，val 激酶 {len(val_k)} 个")

    test_sets = {
        'warm': (warm, build_negatives(warm, num_kinase, per_site_kinases, true_edges, RANDOM_SEED)),
        'cold_kinase': (cold_k_test + cold_k_val, neg_kt + neg_kv),
        'cold_substrate': (cold_s, build_negatives(cold_s, num_kinase, per_site_kinases, true_edges, RANDOM_SEED)),
        'cold_kinase_test_only': (cold_k_test, neg_kt),
        'cold_kinase_val_only': (cold_k_val, neg_kv),
        'cold_kinase_same_layer': (cold_k_test + cold_k_val, neg_kt_same + neg_kv_same),
        'cold_kinase_test_only_same_layer': (cold_k_test, neg_kt_same),
        'cold_kinase_val_only_same_layer': (cold_k_val, neg_kv_same),
    }
    log.info("负样本（各 1:1）: val %d，warm %d，cold-kinase %d（=test 激酶 %d + val 激酶 %d），"
             "cold-substrate %d"
             % (len(val_neg), len(test_sets['warm'][1]), len(test_sets['cold_kinase'][1]),
                len(neg_kt), len(neg_kv), len(test_sets['cold_substrate'][1])))

    # ---- 主管线全配置：similar_to 边、家族大组、模型构造、优化器 ----
    n_sim = add_esm_knn_edges(data, ESM_KNN_K, ESM_SIM_MIN)
    kinase_labels, num_families = load_kinase_family_labels(kinase_names, KINASE_FAMILY_FILE)
    kinase_labels = kinase_labels.to(DEVICE)
    _, family_group_map = build_family_groups(data, kinase_labels, num_families,
                                              NUM_KINASE_GROUPS, RANDOM_SEED)
    site_window = getattr(data['site'], 'window', None)
    motif_len = int(site_window.size(1)) if site_window is not None else 0
    model = HGTTransformer(
        esm_dim=data['kinase'].esm_x.size(1), n2v_dim=data['kinase'].n2v_x.size(1),
        site_dim=data['site'].x.size(1), num_families=num_families,
        hidden_dim=HIDDEN_DIM, num_heads=NUM_HEADS, num_hgt_layers=NUM_HGT_LAYERS,
        num_transformer_layers=NUM_TRANSFORMER_LAYERS, dropout=DROPOUT, motif_len=motif_len,
        num_groups=int(family_group_map.size(1)), family_group_map=family_group_map,
    ).to(DEVICE)
    log.info(f"模型: hidden {HIDDEN_DIM} | motif {motif_len} | 家族 {num_families} | "
             f"大组 {int(family_group_map.size(1))} | similar_to 边 {n_sim}")
    optimizer, _ = build_optimizer(model, LEARNING_RATE, GATE_LR, WEIGHT_DECAY)

    # ---- eval 图：训练边 + PPI + similar_to（真 HeteroData，走 apply_train_edges）----
    train_t = torch.tensor(train_edges, dtype=torch.long).t().contiguous().to(DEVICE)
    graph = data.clone()
    apply_train_edges(graph, train_t, torch.zeros(len(train_edges), dtype=torch.long))
    fam_mask = kinase_labels >= 0

    criterion_link = nn.BCEWithLogitsLoss()
    criterion_family = nn.CrossEntropyLoss(ignore_index=-1)

    def to_batch(edges):
        return (torch.tensor([e[0] for e in edges], dtype=torch.long, device=DEVICE),
                torch.tensor([e[1] for e in edges], dtype=torch.long, device=DEVICE))

    vk_t, vs_t = to_batch(val)
    vn_t, vneg_t = to_batch(val_neg)

    def val_scores():
        model.eval()
        with torch.no_grad():
            emb = model(graph)
            sp = model.interaction_logits(emb['kinase'], emb['site'], vk_t, vs_t)
            sn = model.interaction_logits(emb['kinase'], emb['site'], vn_t, vneg_t)
        model.train()
        return (torch.sigmoid(sp).cpu().numpy(), torch.sigmoid(sn).cpu().numpy())

    def val_auc():
        sp, sn = val_scores()
        y = np.r_[np.ones(len(sp)), np.zeros(len(sn))]
        s = np.r_[sp, sn]
        return roc_auc_score(y, s) if len(set(y)) > 1 else 0.0

    best, patience, best_state = -1.0, 0, None
    pk_t, ps_t = to_batch(train_edges)
    for ep in range(1, args.epochs + 1):
        # 训练负样本每轮重采样（1:1，确定性种子）
        neg = build_negatives(train_edges, num_kinase, per_site_kinases, true_edges,
                              RANDOM_SEED + ep)
        nk_t, ns_t = to_batch(neg)
        optimizer.zero_grad()
        emb = model(graph)
        pp = model.interaction_logits(emb['kinase'], emb['site'], pk_t, ps_t)
        pn = model.interaction_logits(emb['kinase'], emb['site'], nk_t, ns_t)
        loss_link = criterion_link(
            torch.cat([pp, pn]),
            torch.cat([torch.ones_like(pp), torch.zeros_like(pn)]))
        fam_logits = model.predict_family(emb['kinase'])
        loss_family = criterion_family(fam_logits[fam_mask], kinase_labels[fam_mask]) \
            if fam_mask.any() else torch.tensor(0.0, device=DEVICE)
        loss = loss_link + LAMBDA_FAMILY * loss_family
        loss.backward()
        optimizer.step()
        if ep % EVAL_EVERY == 0:
            auc = val_auc()
            log.info(f"Epoch {ep:04d} | loss {loss.item():.4f} (link {loss_link.item():.4f} "
                     f"fam {loss_family.item():.4f}) | val AUROC {auc:.4f}")
            if auc > best:
                best, patience = auc, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience += 1
                if patience >= PATIENCE:
                    log.info(f"早停 @ {ep}（val AUROC 最佳 {best:.4f}）")
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), CKPT_OUT)

    # ---- 阈值校准（验证集 best-F1）与三场景终评 ----
    sp, sn = val_scores()
    y_val = np.r_[np.ones(len(sp)), np.zeros(len(sn))]
    s_val = np.r_[sp, sn]
    threshold = calibrate_threshold(y_val, s_val)
    log.info(f"验证集校准阈值: {threshold:.2f}（val {len(y_val)} 样本）")

    metrics = {}
    for name, (pos, neg) in test_sets.items():
        metrics[name] = eval_scenario(model, graph, pos, neg, threshold)
        m = metrics[name]
        log.info(f"[{name}] Acc={m['Acc']:.4f} AUROC={m['AUROC']:.4f} AUPRC={m['AUPRC']:.4f} "
                 f"FPR={m['FPR']:.4f} @thr {threshold:.2f}（正 {m['n_pos']}，负 {m['n_neg']}）")
    with open(METRICS_OUT, 'w') as f:
        json.dump(metrics, f, indent=2)
    log.info(f"checkpoint: {CKPT_OUT} | 指标: {METRICS_OUT}")


if __name__ == '__main__':
    main()
