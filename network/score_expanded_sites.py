#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P2 离图推理：用冻结 checkpoint 的可复用模块给新增位点打独立排序分。

新位点不进入旧图，也不经过 HGT 与全局 Transformer：
  激酶侧  = 旧图前向一次得到的冻结激酶嵌入
  位点侧  = site_proj(全长蛋白 ESMC) + motif_encoder(31 aa 窗口)
  打分侧  = interaction_mlp + bilinear + 家族原型先验（均冻结）
因此输出命名为 offgraph_logit / offgraph_score，不称为预测概率，也不与旧模型概率混排；
KL、结构可及性与检索谱先验对新位点无对应数据，按缺失处理，不套用 S/T 值。

输出：network/results/offgraph_edges.csv.gz      每个位点 Top-K 稀疏边
      network/results/offgraph_site_summary.csv.gz 位点级极值与分位
      network/results/offgraph_run.json           运行配置与耗时
用法（WSL 项目根目录）：
  python3 network/score_expanded_sites.py --topk 10
  python3 network/score_expanded_sites.py --limit 2000 --out-dir network/results/smoke
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (str(PROJECT_ROOT), str(PROJECT_ROOT / 'model'), str(PROJECT_ROOT / 'data_prep')):
    if p not in sys.path:
        sys.path.insert(0, p)

from model.hgt_transformer import HGTTransformer
from data_prep.add_motif_features import encode_window, parse_fasta

LOG_PATH = PROJECT_ROOT / f"logs/score_expanded_sites_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler(LOG_PATH, mode='a', encoding='utf-8'), logging.StreamHandler()],
)
log = logging.getLogger(__name__)

GRAPH_PATH = PROJECT_ROOT / 'origin_data/joint_hetero_graph_motif.pt'
CKPT_PATH = PROJECT_ROOT / 'model/best_joint_model_trans_20261208_165902.pt'
UNIVERSE = PROJECT_ROOT / 'origin_data/expanded/site_universe.csv.gz'
WINDOWS = PROJECT_ROOT / 'origin_data/expanded/site_windows.fasta'
PROTEIN_FEATURE_DIR = PROJECT_ROOT / 'origin_data/substate/protein_out'
FEATURE_LAYERS = (34, 35, 36)
FLANK = 15


def build_model(ckpt: dict, esm_dim: int, n2v_dim: int, site_dim: int) -> HGTTransformer:
    state = ckpt
    model = HGTTransformer(
        esm_dim=esm_dim, n2v_dim=n2v_dim, site_dim=site_dim,
        num_families=state['family_prototypes'].shape[0],
        hidden_dim=state['site_proj.weight'].shape[0],
        num_heads=4, num_hgt_layers=2, num_transformer_layers=1, dropout=0.2,
        motif_len=state['motif_encoder.pos_embed'].shape[1], motif_vocab=21,
        num_groups=state['family_group_map'].shape[1],
        family_group_map=state['family_group_map'],
    )
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        log.info(f"checkpoint 缺键 {list(missing)}；多余键 {list(unexpected)}")
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    return model


def load_protein_features(needed: set, workers: int = 8) -> dict:
    files = [p for p in PROTEIN_FEATURE_DIR.iterdir() if p.suffix == '.npy' and p.name.split('|')[0] in needed]

    def read_one(path):
        data = np.load(path, allow_pickle=True).item()
        mean = data.get('mean') if isinstance(data, dict) else None
        if not mean:
            return None
        layers = [mean[l].flatten() for l in FEATURE_LAYERS if l in mean]
        if not layers:
            return None
        return path.name.split('|')[0], torch.tensor(np.mean(layers, axis=0), dtype=torch.float)

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(read_one, files))
    return {k: v for k, v in (r for r in results if r) }


def load_official(ckpt_path: str):
    """按官方评分协议装载图与模型（build_protocol 会补建 PPI/邻近边，直接 torch.load 不等价）。"""
    for p in (str(PROJECT_ROOT / 'comparison'), str(PROJECT_ROOT / 'prediction')):
        if p not in sys.path:
            sys.path.insert(0, p)
    import compare_with_ksa as cmp
    level = cmp.log.level
    cmp.log.setLevel(logging.ERROR)
    try:
        data, dims, family_group_map, retrieval_log, _ = cmp.build_protocol()
        model = cmp.load_model(ckpt_path, dims, family_group_map, retrieval_log)
    finally:
        cmp.log.setLevel(level)
    model.eval()
    for prm in model.parameters():
        prm.requires_grad_(False)
    return model, data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default=str(CKPT_PATH))
    ap.add_argument('--graph', default=str(GRAPH_PATH))
    ap.add_argument('--topk', type=int, default=10)
    ap.add_argument('--chunk', type=int, default=256, help='每次计算的位点数')
    ap.add_argument('--limit', type=int, default=0, help='只算前 N 个新位点，用于冒烟')
    ap.add_argument('--include-family-nodes', action='store_true', help='同时给家族节点打分（默认排除）')
    ap.add_argument('--out-dir', default=str(PROJECT_ROOT / 'network/results'))
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model, data = load_official(args.ckpt)
    model = model.to(device)
    data = data.to(device)
    with torch.no_grad():
        out = model(data)
    kinase_emb = out['kinase'].detach()
    kinase_names = list(data['kinase'].node_names)
    keep_k = torch.tensor([i for i, n in enumerate(kinase_names)
                           if args.include_family_nodes or not str(n).startswith('FAMILY_')],
                          device=device)
    kinase_names = [kinase_names[i] for i in keep_k.tolist()]
    kinase_emb = kinase_emb[keep_k]
    log.info(f"冻结激酶嵌入 {tuple(kinase_emb.shape)}；打分激酶 {len(kinase_names)}（家族节点已排除）")

    uni = pd.read_csv(UNIVERSE, dtype={'residue': str, 'epsd_id': str, 'site_key': str,
                                       'uniprot': str, 'status': str, 'exclusion_reason': str},
                      low_memory=False)
    uni = uni[(uni['status'] == 'accepted') & (~uni['in_old_graph']) & uni['epsd_id'].notna()]
    if args.limit:
        uni = uni.head(args.limit)
    log.info(f"待打分新位点 {len(uni):,}")

    windows = parse_fasta(str(WINDOWS))[0] if WINDOWS.exists() else {}
    feats = load_protein_features(set(uni['epsd_id']))
    log.info(f"蛋白特征 {len(feats):,}；窗口 {len(windows):,}")

    rows = []
    valid = []
    for site_key, epsd, acc, pos, res in zip(uni['site_key'], uni['epsd_id'], uni['uniprot'],
                                             uni['position'], uni['residue']):
        w = windows.get(site_key)
        f = feats.get(epsd)
        if w is None or f is None:
            rows.append({'site_key': site_key, 'status': 'missing_feature'})
            continue
        valid.append((site_key, epsd, acc, int(pos), res, w))
    log.info(f"可打分 {len(valid):,}；缺特征 {sum(1 for r in rows if r.get('status')):,}")

    t0 = time.time()
    edges, summaries = [], []
    win_arr = np.stack([encode_window(v[5], FLANK) for v in valid]) if valid else np.zeros((0, 2 * FLANK + 1))
    win_t = torch.tensor(win_arr, dtype=torch.long)
    feat_t = torch.stack([feats[v[1]] for v in valid]) if valid else torch.zeros((0, 1))

    with torch.no_grad():
        fam_probs = torch.softmax(model.predict_family(kinase_emb), dim=-1)
        pref = fam_probs @ model.family_prototypes
        sqrt_d = kinase_emb.size(-1) ** 0.5
        for start in range(0, len(valid), args.chunk):
            end = min(start + args.chunk, len(valid))
            s_x = model.site_proj(feat_t[start:end].to(device))
            s_x = s_x + model.motif_encoder(win_t[start:end].to(device))
            b = s_x.size(0)
            k = kinase_emb.size(0)
            k_rep = kinase_emb.unsqueeze(0).expand(b, k, -1)
            s_rep = s_x.unsqueeze(1).expand(b, k, -1)
            feats_cat = torch.cat([k_rep, s_rep, k_rep * s_rep, (k_rep - s_rep).abs()], dim=-1)
            logits = model.interaction_mlp(feats_cat).squeeze(-1)
            bilinear = (k_rep * (s_rep @ model.bilinear_w.t())).sum(-1) / sqrt_d
            logits = logits + model.bilinear_gate * bilinear
            prior = (pref.unsqueeze(0).expand(b, k, -1) * s_rep).sum(-1) / sqrt_d
            logits = logits + model.prior_weight * prior

            kk = min(args.topk, k)
            vals, idx = torch.topk(logits, kk, dim=1)
            vals_cpu, idx_cpu = vals.cpu(), idx.cpu()
            rank_pct = torch.arange(1, kk + 1).float() / k
            for i in range(b):
                site_key, epsd, acc, pos, res, _ = valid[start + i]
                v = vals_cpu[i]
                summaries.append({'site_key': site_key, 'uniprot': acc, 'position': pos, 'residue': res,
                                  'offgraph_logit_max': float(v[0]), 'offgraph_score_max': float(torch.sigmoid(v[0])),
                                  'n_kinase_scored': int(k), 'topk': int(kk)})
                for r in range(kk):
                    edges.append({'site_key': site_key, 'uniprot': acc, 'position': pos, 'residue': res,
                                  'kinase': kinase_names[int(idx_cpu[i, r])],
                                  'offgraph_logit': float(v[r]),
                                  'offgraph_score': float(torch.sigmoid(v[r])),
                                  'rank': r + 1, 'rank_pct': float(rank_pct[r])})
            if start % (args.chunk * 20) == 0:
                log.info(f"进度 {end:,}/{len(valid):,}，用时 {time.time() - t0:.1f}s")

    edges_df = pd.DataFrame(edges)
    if not edges_df.empty:
        edges_df = edges_df.sort_values(['site_key', 'rank'])
    edges_df.to_csv(out_dir / 'offgraph_edges.csv.gz', index=False, compression='gzip')
    pd.DataFrame(summaries).to_csv(out_dir / 'offgraph_site_summary.csv.gz', index=False, compression='gzip')

    run = {
        'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'ckpt': str(args.ckpt),
        'n_kinase_scored': int(len(kinase_names)),
        'n_sites_requested': int(len(uni)),
        'n_sites_scored': int(len(valid)),
        'n_sites_missing_feature': int(sum(1 for r in rows if r.get('status'))),
        'topk': args.topk,
        'n_edges': int(len(edges_df)),
        'elapsed_sec': round(time.time() - t0, 1),
        'gates': {'bilinear_gate': float(model.bilinear_gate), 'prior_weight': float(model.prior_weight),
                  'kl_gate': float(model.kl_gate), 'struct_gate': float(model.struct_gate),
                  'retrieval_gate': float(model.retrieval_gate)},
        'note': 'offgraph_score 不含 HGT、全局 Transformer、KL、结构可及性与检索谱先验，不等价于模型概率',
    }
    (out_dir / 'offgraph_run.json').write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding='utf-8')
    log.info(f"稀疏边 {len(edges_df):,}；位点 {len(valid):,}；用时 {run['elapsed_sec']}s -> {out_dir}")


if __name__ == '__main__':
    main()
