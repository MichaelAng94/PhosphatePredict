#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P3 家族拖累激酶诊断：拆解 PKA / TAF1 / LRRK 这类全候选 AP≈0 的失败模式。

用法（WSL 项目根目录）:
    python3 train/diagnose_kinases.py --families PKA TAF1 LRRK
    python3 train/diagnose_kinases.py --kinases PRKACA TAF1 --topn 20

对 --split（默认 test）中家族/名字匹配的每个激酶输出：
  1. 边层级画像：特定注释正边数、家族层面位点移除数、（若目标是家族节点）其成员归属；
  2. 每条正边在全候选排序中的秩（是否排得进 top）；
  3. top-N 预测候选的注释来源分解——重点看"其它激酶已注释位点"占比
     （这些是未标注真底物最集中的部分，高占比说明排序方向是对的、只是正例太少）；
  4. 训练集中同家族成员名单（近亲可继承性）。
协议与训练完全一致（同划分/同 mask/同 gate 冻结），结论可直接对照训练日志。
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (str(PROJECT_ROOT), str(Path(__file__).resolve().parent)):
    if p not in sys.path:
        sys.path.insert(0, p)

from train_hgt_no_transformer import (
    DEVICE, GRAPH_PATH, KINASE_FAMILY_FILE, RANDOM_SEED, SPLIT_MODE,
    ESM_KNN_K, ESM_SIM_MIN, NUM_KINASE_GROUPS,
    USE_RETRIEVAL_PROFILE, ABLATE_RETRIEVAL_PRIOR,
    RETRIEVAL_TOP_M, RETRIEVAL_TAU, RETRIEVAL_SCALE,
    RETRIEVAL_CONF_CENTER, RETRIEVAL_CONF_TEMP, FULL_RANK_SITE_CHUNK,
    load_kinase_family_labels, add_esm_knn_edges, build_family_groups,
    build_true_edge_maps, build_retrieval_profile, load_checkpoint,
    HGTTransformerNoTransformer, _score_kinase_all_sites,
)
from data_prep.edge_levels import (
    LEVEL_FAMILY, LEVEL_AUTOPHOS, read_edge_levels, split_edges,
    apply_family_context, apply_train_edges, masked_sites,
)
from data_prep.kinase_names import KinaseNamer, load_family_table


def build_protocol():
    """复现训练脚本 main() 的数据构建段（只构建、不训练）。"""
    data = torch.load(GRAPH_PATH, map_location=DEVICE, weights_only=False)
    kinase_names = list(data['kinase'].node_names)
    num_kinase = len(kinase_names)
    num_site = data['site'].x.size(0)
    site_names = list(data['site'].node_names)
    kinase_labels, num_families, family_names = load_kinase_family_labels(
        kinase_names, KINASE_FAMILY_FILE, return_names=True)

    full_edge_index = data['kinase', 'phosphorylates', 'site'].edge_index
    edge_level, family_members = read_edge_levels(data)
    split = split_edges(full_edge_index, edge_level, num_kinase, RANDOM_SEED, SPLIT_MODE)
    kinase_sites, site_kinases = build_true_edge_maps(full_edge_index)
    _, mask_sites = apply_family_context(kinase_sites, site_kinases, family_members, num_site)

    add_esm_knn_edges(data, ESM_KNN_K, ESM_SIM_MIN)
    _, family_group_map = build_family_groups(
        data, kinase_labels, num_families, NUM_KINASE_GROUPS, RANDOM_SEED)

    retrieval_log = None
    if USE_RETRIEVAL_PROFILE:
        retrieval_kmask = torch.zeros(num_kinase, dtype=torch.bool, device=full_edge_index.device)
        retrieval_kmask[split['train_specific'][0]] = True
        retrieval_log, _, _ = build_retrieval_profile(
            data['kinase'].esm_x, retrieval_kmask, split['train'], num_site,
            top_m=RETRIEVAL_TOP_M, tau=RETRIEVAL_TAU, scale=RETRIEVAL_SCALE,
            conf_center=RETRIEVAL_CONF_CENTER, conf_temp=RETRIEVAL_CONF_TEMP,
        )

    train_data = data.clone()
    apply_train_edges(train_data, split['train'], split['train_level'])

    # 边层级集合：家族层面边 (k,s) / 自磷酸化边，用于 top 候选的注释来源分类
    lvl_np = edge_level.cpu().numpy() if torch.is_tensor(edge_level) else np.asarray(edge_level)
    ei_np = full_edge_index.cpu().numpy()
    fam_pair = set(zip(*[ei_np[:, lvl_np == LEVEL_FAMILY][0].tolist(),
                         ei_np[:, lvl_np == LEVEL_FAMILY][1].tolist()]))
    auto_pair = set(zip(*[ei_np[:, lvl_np == LEVEL_AUTOPHOS][0].tolist(),
                          ei_np[:, lvl_np == LEVEL_AUTOPHOS][1].tolist()]))

    return dict(
        data=data, train_data=train_data, kinase_names=kinase_names,
        site_names=site_names, kinase_labels=kinase_labels, family_names=family_names,
        family_members=family_members, split=split, site_kinases=site_kinases,
        mask_sites=mask_sites, retrieval_log=retrieval_log,
        num_site=num_site, fam_pair=fam_pair, auto_pair=auto_pair,
        esm_dim=data['kinase'].esm_x.size(1), n2v_dim=data['kinase'].n2v_x.size(1),
        site_dim=data['site'].x.size(1),
        num_families=num_families, family_group_map=family_group_map,
    )


def build_model_and_embed(P, ckpt_path):
    motif_len = int(P['data']['site'].window.size(1)) \
        if getattr(P['data']['site'], 'window', None) is not None else 0
    model = HGTTransformerNoTransformer(
        esm_dim=P['esm_dim'], n2v_dim=P['n2v_dim'], site_dim=P['site_dim'],
        num_families=P['num_families'], hidden_dim=512, num_heads=4,
        num_hgt_layers=2, num_transformer_layers=0, dropout=0.25,
        motif_len=motif_len, num_groups=int(P['family_group_map'].size(1)),
        family_group_map=P['family_group_map'],
    ).to(DEVICE)
    model.retrieval_profile = P['retrieval_log'].to(DEVICE) if P['retrieval_log'] is not None else None
    if ABLATE_RETRIEVAL_PRIOR:
        model.retrieval_gate.requires_grad_(False)
    state = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(state)
    model.eval()
    with torch.no_grad():
        emb = model(P['train_data'])
    return model, emb


def diagnose_kinase(k_id, P, model, emb, topn):
    """单个激酶的完整失败模式拆解，返回结构化文本。"""
    kname = P['kinase_names'][k_id]
    site_names, site_kinases, split = P['site_names'], P['site_kinases'], P['split']
    kn = P['kinase_names']
    lab = int(P['kinase_labels'][k_id])
    fam_name = P['family_names'][lab] if 0 <= lab < len(P['family_names']) else 'UNLABELED'

    # ---- 1. 全候选打分（含家族层面位点移除，与评估口径一致）----
    with torch.no_grad():
        scores = _score_kinase_all_sites(
            model, emb['kinase'], emb['site'], k_id, P['num_site'],
            site_chunk=FULL_RANK_SITE_CHUNK)
    masked = masked_sites(P['mask_sites'], k_id)
    if masked is not None:
        scores[masked.to(scores.device)] = float('-inf')
    order = torch.argsort(scores, descending=True).cpu().numpy()
    rank_of = np.empty(P['num_site'], dtype=np.int64)
    rank_of[order] = np.arange(1, P['num_site'] + 1)

    # ---- 2. 正边（特定注释）的秩 ----
    tei = split['test'].cpu().numpy() if torch.is_tensor(split['test']) else split['test']
    pos_s = tei[1, tei[0] == k_id]
    pos_ranks = [int(rank_of[s]) for s in pos_s]

    # ---- 3. top-N 候选的注释来源分解 ----
    lines = []
    n_annot, n_unannot = 0, 0
    for s in order[:topn]:
        anns = site_kinases.get(int(s), [])
        other_k = [kn[a] for a in anns if a != k_id]
        tag = '其它激酶注释' if other_k else ('自磷酸化' if (k_id, int(s)) in P['auto_pair'] else '无注释')
        if other_k:
            n_annot += 1
            lines.append(f"    top{int(rank_of[s]):<5} {site_names[s]:<16} <- {', '.join(other_k[:4])}"
                         f"{' 等' if len(other_k) > 4 else ''}")
        else:
            n_unannot += 1
            if len(lines) < topn and other_k == [] and tag != '无注释':
                lines.append(f"    top{int(rank_of[s]):<5} {site_names[s]:<16} ({tag})")

    # ---- 4. 家族层面移除规模 + 同家族训练近亲 ----
    n_masked = 0 if masked is None else int(np.asarray(masked).size)
    train_k = set(int(x) for x in split['train_k'])
    fam_train = [kn[m] for m in range(len(kn))
                 if int(P['kinase_labels'][m]) == lab and m in train_k and m != k_id]
    fam_all = [kn[m] for m in range(len(kn)) if int(P['kinase_labels'][m]) == lab and m != k_id]

    out = [f"\n=== {kname}（家族 {fam_name}）===",
           f"  正边(特定注释): {len(pos_s)} 条 | 家族层面位点移除: {n_masked} 个",
           f"  正边秩: {pos_ranks if pos_ranks else '（无）'}"
           f"{'  ← 全部跌出 top200，排序未对准' if pos_ranks and min(pos_ranks) > 200 else ''}",
           f"  top{topn} 候选来源: 其它激酶已注释 {n_annot} / 无注释 {n_unannot}"
           f"  {'← 大量命中未标注真底物（排序方向正确、正例太少）' if n_annot >= topn * 0.4 else ''}",
           f"  同家族训练近亲({len(fam_train)}): {', '.join(fam_train[:8]) or '（无）'}"
           f" | 家族全部成员({len(fam_all)})"]
    out.extend(lines[:min(len(lines), topn)])
    return '\n'.join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--families', nargs='*', default=[], help='按家族名过滤（如 PKA TAF1 LRRK）')
    ap.add_argument('--kinases', nargs='*', default=[], help='按激酶名过滤（规范化别名自动匹配）')
    ap.add_argument('--split', default='test', choices=['test', 'val'])
    ap.add_argument('--ckpt', default=None, help='checkpoint 路径（默认最新 no_transformer checkpoint）')
    ap.add_argument('--topn', type=int, default=20)
    args = ap.parse_args()

    P = build_protocol()
    ckpt = args.ckpt
    if ckpt is None:
        # 默认取 model/ 下最新的 no_transformer checkpoint
        cands = sorted(Path(PROJECT_ROOT, 'model').glob('best_joint_model_no_transformer_*.pt'))
        if not cands:
            print('未找到 checkpoint，请用 --ckpt 指定'); sys.exit(1)
        ckpt = str(cands[-1])
    print(f"checkpoint: {ckpt}")
    model, emb = build_model_and_embed(P, ckpt)

    namer = KinaseNamer.load()
    kn = P['kinase_names']
    split_names = set(P['split'][f'{args.split}_k']) if args.split == 'test' else set(P['split']['val_k'])
    split_names = {kn[int(i)] if str(i).isdigit() else str(i) for i in split_names}
    # split['test_k'] 是激酶名数组（split_edges 返回），直接按字符串处理
    split_names = set(str(x) for x in (P['split']['test_k'] if args.split == 'test' else P['split']['val_k']))

    targets = []
    for k_id in range(len(kn)):
        if kn[k_id] not in split_names:
            continue
        lab = int(P['kinase_labels'][k_id])
        fam = P['family_names'][lab] if 0 <= lab < len(P['family_names']) else None
        hit_fam = any(f.upper() == (fam or '').upper() for f in args.families)
        canon = namer.canonical(kn[k_id]) if hasattr(namer, 'canonical') else kn[k_id]
        hit_name = any(namer.canonical(x) in (kn[k_id], canon) or x.upper() == kn[k_id].upper()
                      for x in args.kinases)
        if hit_fam or hit_name:
            targets.append(k_id)

    if not targets:
        print(f'{args.split} 中无匹配激酶。家族可选: '
              f'{sorted({P["family_names"][int(P["kinase_labels"][k])] for k in range(len(kn)) if int(P["kinase_labels"][k]) >= 0 and kn[k] in split_names})}')
        sys.exit(0)

    print(f'诊断 {len(targets)} 个 {args.split} 激酶')
    for k_id in targets:
        print(diagnose_kinase(k_id, P, model, emb, args.topn))


if __name__ == '__main__':
    main()
