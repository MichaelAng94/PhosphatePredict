#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P3 独立验收：检查离图路径能否稳定排序，并与可用基线比较。

1) 旧位点回放：对旧图内位点走同一离图路径，与模型在图内给出的概率比较（逐位点 Spearman、Top-5 重叠）。
2) 外部注释基准：新增位点上取 PSP/EPSD/UniProt 已知激酶标注，把标注激酶在 376 个候选激酶中的排名与 AP 作为排序能力。
3) 基线：序列窗口单独编码（seq-only）与全长蛋白 ESMC 单独编码（protein-only），与完整离图路径对照。
按 S/T/Y 分层报告；只用观测标注，不用模型输出当真值。

输出：network/results/eval_replay.csv、eval_benchmark.csv、evaluation_report.md、evaluation_run.json
用法（WSL 项目根目录）：python3 network/evaluate_expanded_sites.py
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (str(PROJECT_ROOT), str(PROJECT_ROOT / 'model'), str(PROJECT_ROOT / 'data_prep')):
    if p not in sys.path:
        sys.path.insert(0, p)

from model.hgt_transformer import HGTTransformer
from data_prep.add_motif_features import encode_window, parse_fasta
from network.score_expanded_sites import (CKPT_PATH, GRAPH_PATH, PROTEIN_FEATURE_DIR, UNIVERSE, WINDOWS,
                                          load_official, load_protein_features)

LOG_PATH = PROJECT_ROOT / f"logs/evaluate_expanded_sites_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler(LOG_PATH, mode='a', encoding='utf-8'), logging.StreamHandler()],
)
log = logging.getLogger(__name__)

PRED_PATH = PROJECT_ROOT / 'prediction/kinase_substrate_predictions.csv'
TOTAL_FASTA = PROJECT_ROOT / 'origin_data/Total.fasta'
EPSD_PAIRS = PROJECT_ROOT / 'origin_data/kinase_substrate_pairs_detailed.csv'
PSP_PATH = PROJECT_ROOT / 'origin_data/PhosphoSitePlus.txt'
FLANK = 15
OUT_DIR = PROJECT_ROOT / 'network/results'


def embed(model, feats, wins, mode='both'):
    s = model.site_proj(feats)
    if mode in ('both', 'seq'):
        s = s + model.motif_encoder(wins)
    return s


def score_all(model, s_emb, kinase_emb, chunk=128):
    sqrt_d = kinase_emb.size(-1) ** 0.5
    fam_probs = torch.softmax(model.predict_family(kinase_emb), dim=-1)
    pref = fam_probs @ model.family_prototypes
    outs = []
    for start in range(0, s_emb.size(0), chunk):
        s = s_emb[start:start + chunk]
        b, k = s.size(0), kinase_emb.size(0)
        k_rep = kinase_emb.unsqueeze(0).expand(b, k, -1)
        s_rep = s.unsqueeze(1).expand(b, k, -1)
        cat = torch.cat([k_rep, s_rep, k_rep * s_rep, (k_rep - s_rep).abs()], dim=-1)
        lg = model.interaction_mlp(cat).squeeze(-1)
        lg = lg + model.bilinear_gate * (k_rep * (s_rep @ model.bilinear_w.t())).sum(-1) / sqrt_d
        lg = lg + model.prior_weight * (pref.unsqueeze(0).expand(b, k, -1) * s_rep).sum(-1) / sqrt_d
        outs.append(lg)
    return torch.cat(outs, dim=0)


def build_windows_from_total(df: pd.DataFrame) -> dict:
    """旧图位点未生成窗口文件，从 Total.fasta 现场截取 ±15 窗口。"""
    need = {}
    for epsd, res, pos, key in zip(df['epsd_id'], df['residue'], df['position'].astype(int), df['site_key']):
        need.setdefault(epsd, []).append((str(res)[0].upper(), pos, key))
    out = {}
    state = {'epsd': None, 'chunks': []}

    def flush():
        epsd = state['epsd']
        if epsd not in need:
            return
        seq = ''.join(state['chunks']).upper()
        for res, pos, key in need[epsd]:
            i = pos - 1
            if i < 0 or i >= len(seq):
                continue
            left = seq[max(0, i - FLANK):i]
            right = seq[i + 1:i + 1 + FLANK]
            out[key] = '-' * (FLANK - len(left)) + left + res + right + '-' * (FLANK - len(right))

    with open(TOTAL_FASTA) as f:
        for line in f:
            if line.startswith('>'):
                flush()
                state['epsd'] = line[1:].split('|')[0]
                state['chunks'] = []
            else:
                state['chunks'].append(line.strip())
        flush()
    return out


def site_table(only_old: bool, labeled_only: bool) -> pd.DataFrame:
    uni = pd.read_csv(UNIVERSE, dtype={'residue': str, 'epsd_id': str, 'site_key': str,
                                       'uniprot': str, 'status': str}, low_memory=False)
    uni = uni[(uni['status'] == 'accepted') & uni['epsd_id'].notna()]
    flag = uni['in_old_graph'].astype(str).str.lower() == 'true'
    uni = uni[flag] if only_old else uni[~flag]
    if labeled_only:
        uni = uni[uni['has_kinase_label'].astype(str).str.lower() == 'true']
    return uni


def label_index() -> dict:
    """位点键 -> 已知激酶集合（PSP/EPSD 观测注释，按规范名统一）。"""
    from kinase_names import KinaseNamer
    namer = KinaseNamer.load()
    labels = {}
    pairs = uni_uniprot_epsd()
    acc_to_epsd = {}
    for acc, epsd in zip(pairs['uniprot'], pairs['epsd_id']):
        acc_to_epsd.setdefault(acc, epsd)
    for path, sep in ((EPSD_PAIRS, ','), (PSP_PATH, '\t')):
        df = pd.read_csv(path, sep=sep, dtype=str)
        df.columns = [c.strip() for c in df.columns]
        df = df.dropna(subset=['UniProt', 'Position'])
        for acc, token, kin in zip(df['UniProt'], df['Position'], df['Kinase']):
            token = str(token).strip()
            if len(token) < 2:
                continue
            epsd = acc_to_epsd.get(str(acc).strip().upper())
            if not epsd:
                continue
            name = namer.canonical(kin, semantics='symbol')
            if name:
                labels.setdefault(f"{epsd}_{token[0].upper()}{token[1:]}", set()).add(name)
    return labels


_UNI_CACHE = {}


def uni_uniprot_epsd() -> pd.DataFrame:
    if 'df' not in _UNI_CACHE:
        uni = pd.read_csv(UNIVERSE, dtype={'epsd_id': str, 'uniprot': str, 'site_key': str}, low_memory=False)
        _UNI_CACHE['df'] = uni.dropna(subset=['epsd_id']).drop_duplicates(['uniprot', 'epsd_id'])
    return _UNI_CACHE['df']


def per_site_metrics(labels: dict, sites: list, logits: np.ndarray, k_names: list, topk=5) -> pd.DataFrame:
    name_idx = {n: i for i, n in enumerate(k_names)}
    rows = []
    for i, site in enumerate(sites):
        pos = [name_idx[k] for k in labels.get(site, set()) if k in name_idx]
        if not pos:
            continue
        order = np.argsort(-logits[i])
        ranks = np.empty_like(order)
        ranks[order] = np.arange(1, len(order) + 1)
        y = np.zeros(len(k_names), dtype=int)
        y[pos] = 1
        rows.append({
            'site': site,
            'n_label': len(pos),
            'median_rank': float(np.median(ranks[pos])),
            'hits_at_5': int(sum(ranks[p] <= topk for p in pos)),
            'ap': float(average_precision_score(y, logits[i])),
        })
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, data = load_official(str(CKPT_PATH))
    model = model.to(device)
    data = data.to(device)
    with torch.no_grad():
        out = model(data)
        kin_emb = out['kinase'].detach()
        site_emb_in = out['site'].detach()
    k_names = [str(n) for n in data['kinase'].node_names]
    keep = [i for i, n in enumerate(k_names) if not n.startswith('FAMILY_')]
    k_names = [k_names[i] for i in keep]
    kin_emb = kin_emb[keep]
    site_names_in = [str(n) for n in data['site'].node_names]
    site_pos_in = {s: i for i, s in enumerate(site_names_in)}
    log.info(f"官方协议图：激酶 {len(k_names)}，位点 {len(site_names_in)}")

    windows = parse_fasta(str(WINDOWS))[0]
    old_all = site_table(only_old=True, labeled_only=False)
    lack = old_all[~old_all['site_key'].isin(windows)]
    if len(lack):
        windows.update(build_windows_from_total(lack))
        log.info(f"现场截取旧位点窗口 {len(lack):,}")

    # ---------- 1) 旧位点回放 ----------
    old = old_all
    old = old[old['site_key'].isin(windows)]
    feats_all = load_protein_features(set(old['epsd_id']))
    old = old[old['epsd_id'].isin(feats_all)]
    log.info(f"回放位点 {len(old):,}")

    win = torch.tensor(np.stack([encode_window(windows[s], FLANK) for s in old['site_key']]), dtype=torch.long)
    feat = torch.stack([feats_all[e] for e in old['epsd_id']])

    with torch.no_grad():
        s_emb = embed(model, feat.to(device), win.to(device))
        lg = score_all(model, s_emb, kin_emb).cpu().numpy()
        in_pos = [site_pos_in.get(s, -1) for s in old['site_key']]
        has_in = [i for i, p in enumerate(in_pos) if p >= 0]
        lg_in = np.full_like(lg, np.nan)
        if has_in:
            lg_in[has_in] = score_all(model, site_emb_in[[in_pos[i] for i in has_in]], kin_emb).cpu().numpy()
    name_idx = {n: i for i, n in enumerate(k_names)}
    site_row = {s: i for i, s in enumerate(old['site_key'])}

    pred = pd.read_csv(PRED_PATH, dtype={'site': str})[['kinase', 'site', 'probability']]
    pred = pred[pred['site'].isin(set(old['site_key']))]

    def replay(mat, label):
        rows = []
        for site, grp in pred.groupby('site'):
            row = mat[site_row[site]]
            if np.isnan(row).all():
                continue
            common = [k for k in grp['kinase'] if k in name_idx]
            if len(common) < 5:
                continue
            cols = [name_idx[k] for k in common]
            ingraph = grp.set_index('kinase').loc[common, 'probability'].values.astype(float)
            top5_in = set(grp.nlargest(5, 'probability')['kinase'])
            top5_og = {k_names[i] for i in np.argsort(-row)[:5]}
            rows.append({'site': site, 'n_common': len(common),
                         'spearman': float(spearmanr(ingraph, row[cols]).correlation),
                         'top5_overlap': len(top5_in & top5_og) / 5})
        df = pd.DataFrame(rows)
        log.info(f"{label}：位点 {len(df):,}，Spearman 中位 {df['spearman'].median():.3f}，"
                 f"Top5 重叠均值 {df['top5_overlap'].mean():.3f}")
        return df

    anchor = replay(lg_in, '图内复现（自检）')
    replay_df = replay(lg, '离图回放')
    replay_df.to_csv(OUT_DIR / 'eval_replay.csv', index=False)

    # ---------- 2) 新位点外部注释基准 ----------
    labels = label_index()
    new = site_table(only_old=False, labeled_only=True)
    new = new[new['site_key'].isin(labels)]
    new = new[new['site_key'].isin(windows)]
    feats_new = load_protein_features(set(new['epsd_id']))
    new = new[new['epsd_id'].isin(feats_new)]
    log.info(f"外部标注新位点 {len(new):,}")

    results = []
    if len(new):
        feat_n = torch.stack([feats_new[e] for e in new['epsd_id']]).to(device)
        win_n = torch.tensor(np.stack([encode_window(windows[s], FLANK) for s in new['site_key']]), dtype=torch.long).to(device)
        with torch.no_grad():
            variants = {
                'offgraph': embed(model, feat_n, win_n, 'both'),
                'seq_only': model.motif_encoder(win_n),
                'protein_only': model.site_proj(feat_n),
            }
            scores = {k: score_all(model, v, kin_emb).cpu().numpy() for k, v in variants.items()}
        for variant, mat in scores.items():
            m = per_site_metrics(labels, list(new['site_key']), mat, k_names)
            if m.empty:
                continue
            m['variant'] = variant
            m = m.merge(new[['site_key', 'residue']].rename(columns={'site_key': 'site'}), on='site', how='left')
            results.append(m)
        bench = pd.concat(results, ignore_index=True)
        bench.to_csv(OUT_DIR / 'eval_benchmark.csv', index=False)
        summary = bench.groupby(['variant', 'residue']).agg(
            n_sites=('site', 'count'), ap_mean=('ap', 'mean'), median_rank=('median_rank', 'median'),
            hits_at_5_rate=('hits_at_5', 'mean')).reset_index()
        total = bench.groupby('variant').agg(n_sites=('site', 'count'), ap_mean=('ap', 'mean'),
                                             median_rank=('median_rank', 'median'),
                                             hits_at_5_rate=('hits_at_5', 'mean')).reset_index()
        total.insert(1, 'residue', 'ALL')
        summary = pd.concat([total, summary], ignore_index=True).sort_values(['variant', 'residue'])
        summary.to_csv(OUT_DIR / 'eval_benchmark_summary.csv', index=False)
    else:
        summary = pd.DataFrame()

    report = [f"# 离图路径验收（{datetime.now():%Y-%m-%d %H:%M}）", "",
              f"- 打分激酶：{len(k_names)}（家族节点已排除）；图内位点 {len(site_names_in):,}（官方评分协议）",
              f"- 自检（图内表示回放）：{len(anchor):,} 个位点；Spearman 中位 {anchor['spearman'].median():.3f}，"
              f"Top-5 重叠均值 {anchor['top5_overlap'].mean():.3f}",
              f"- 离图回放：{len(replay_df):,} 个位点；Spearman 中位 {replay_df['spearman'].median():.3f}，"
              f"Top-5 重叠均值 {replay_df['top5_overlap'].mean():.3f}",
              f"- 外部标注新位点：{len(new):,} 个（PSP/EPSD 观测标注，未进入旧图训练）", ""]
    if not summary.empty:
        report.append("| 变体 | 残基 | 位点数 | 平均 AP | 中位排名 | Hits@5 |")
        report.append("|---|---|---|---|---|---|")
        for _, r in summary.iterrows():
            report.append(f"| {r['variant']} | {r['residue']} | {int(r['n_sites'])} | {r['ap_mean']:.3f} | "
                          f"{r['median_rank']:.1f} | {r['hits_at_5_rate']:.3f} |")
        report.append("")
        report.append("说明：`offgraph` 为完整离图路径；`seq_only` 只用 31 aa 窗口编码；`protein_only` 只用全长蛋白 ESMC。"
                      "候选激酶固定为 376 个，标签来自观测注释，未使用模型输出；"
                      "离图路径缺少 HGT/全局 Transformer 与 KL/检索谱/结构先验，分值与核心网络概率不同口径。")
    (OUT_DIR / 'evaluation_report.md').write_text('\n'.join(report), encoding='utf-8')

    run = {'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'n_kinase': len(k_names),
           'anchor_spearman_median': float(anchor['spearman'].median()) if len(anchor) else None,
           'n_replay_sites': int(len(replay_df)),
           'replay_spearman_median': float(replay_df['spearman'].median()) if len(replay_df) else None,
           'replay_top5_overlap_mean': float(replay_df['top5_overlap'].mean()) if len(replay_df) else None,
           'n_benchmark_sites': int(len(new))}
    (OUT_DIR / 'evaluation_run.json').write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding='utf-8')
    log.info('验收完成：' + str(OUT_DIR))


if __name__ == '__main__':
    main()
