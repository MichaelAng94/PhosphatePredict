#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
离图路径重新验收（计划 §5.4）。

验收位点：B 层观测位点（实验观测、不在旧图），带模型激酶库内的已知激酶标注；
按是否与 KinoPlex 结构预测池重叠分成两组分别报告。
对照路径：完整离图路径（site_proj + motif）、仅序列窗口、仅蛋白特征；候选激酶固定为模型库 376 个。
另保留旧图位点的图内回放自检（确认打分口径与官方评分一致）。
只用观测标注，不用模型输出当真值。

输出：network/results/eval_replay.csv、eval_benchmark.csv、eval_benchmark_summary.csv、
      evaluation_report.md、evaluation_run.json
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

from data_prep.add_motif_features import encode_window, parse_fasta
from network.score_expanded_sites import (CKPT_PATH, PROTEIN_FEATURE_DIR, UNIVERSE, WINDOWS,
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
TIERS_PATH = PROJECT_ROOT / 'origin_data/expanded/site_tiers.csv.gz'
EPSD_PAIRS = PROJECT_ROOT / 'origin_data/kinase_substrate_pairs_detailed.csv'
PSP_PATH = PROJECT_ROOT / 'origin_data/PhosphoSitePlus.txt'
UNIPROT_PHOSPHO = PROJECT_ROOT / 'prediction/uniprot_phosphorylation.tsv'
FLANK = 15
OUT_DIR = PROJECT_ROOT / 'network/results'
PSEUDO_KINASES = {'AUTOCATALYSIS', 'UNASSIGNED', 'N/A', '-', 'NONE'}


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
    """旧图位点没有窗口文件，从 Total.fasta 现场截取 ±15 窗口。"""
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


def load_tiers() -> pd.DataFrame:
    t = pd.read_csv(TIERS_PATH, dtype=str, low_memory=False)
    t['position'] = pd.to_numeric(t['position'], errors='coerce')
    t = t[t['position'].notna()]
    t['position'] = t['position'].astype(int)
    return t


def label_index(tiers: pd.DataFrame, namer) -> dict:
    """site_key -> 已知激酶（规范名，限模型库可评估者）。三个观测来源合并。"""
    acc_pos = {}
    for acc, pos, key in zip(tiers['uniprot'], tiers['position'], tiers['site_key']):
        if isinstance(acc, str):
            acc_pos.setdefault((acc.strip(), int(pos)), key)
    epsd_pos = set(zip(tiers['epsd_id'], tiers['site_key']))

    labels = {}

    def add(kinase, key, source):
        if not isinstance(kinase, str) or not kinase.strip():
            return
        if kinase.strip().upper() in PSEUDO_KINASES:
            return
        kin = namer.canonical(kinase, semantics='symbol')
        if kin:
            labels.setdefault(key, {}).setdefault(kin, set()).add(source)

    pairs = pd.read_csv(EPSD_PAIRS, dtype=str)
    for k, e, pos, src in zip(pairs['Kinase'], pairs['EPSD_ID'], pairs['Position'], pairs['Source']):
        if isinstance(e, str) and isinstance(pos, str):
            key = f"{e.strip()}_{pos.strip()}"
            if (e.strip(), key) in epsd_pos:
                add(k, key, f'EPSD:{src}')

    psp = pd.read_csv(PSP_PATH, sep='\t', dtype=str)
    for k, e, pos in zip(psp['Kinase'], psp['EPSD ID'], psp['Position']):
        if isinstance(e, str) and isinstance(pos, str):
            key = f"{e.strip()}_{pos.strip()}"
            if (e.strip(), key) in epsd_pos:
                add(k, key, 'PSP')

    up = pd.read_csv(UNIPROT_PHOSPHO, sep='\t', dtype=str)
    for u, p, k in zip(up['UniProt'], up['Position'], up['Kinase']):
        if not str(p).isdigit():
            continue
        key = acc_pos.get((str(u).strip(), int(p)))
        if key:
            add(k, key, 'UniProt:MOD_RES')
    return labels


def per_site_metrics(labels: dict, sites: list, logits: np.ndarray, k_names: list, topk=5) -> pd.DataFrame:
    name_idx = {n: i for i, n in enumerate(k_names)}
    rows = []
    for i, site in enumerate(sites):
        pos = [name_idx[k] for k in labels.get(site, {}) if k in name_idx]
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
            'ap_random': len(pos) / len(k_names),
        })
    return pd.DataFrame(rows)


def summarize(bench: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (variant, group, residue), g in bench.groupby(['variant', 'group', 'residue']):
        rows.append({'variant': variant, 'group': group, 'residue': residue,
                     'n_sites': len(g), 'ap_mean': g['ap'].mean(), 'ap_random': g['ap_random'].mean(),
                     'median_rank': g['median_rank'].median(), 'hits_at_5_rate': g['hits_at_5'].mean()})
    for (variant, group), g in bench.groupby(['variant', 'group']):
        rows.append({'variant': variant, 'group': group, 'residue': 'ALL',
                     'n_sites': len(g), 'ap_mean': g['ap'].mean(), 'ap_random': g['ap_random'].mean(),
                     'median_rank': g['median_rank'].median(), 'hits_at_5_rate': g['hits_at_5'].mean()})
    out = pd.DataFrame(rows)
    order = {'ALL': 0, 'S': 1, 'T': 2, 'Y': 3}
    return out.sort_values(['group', 'variant', 'residue'], key=lambda s: s.map(order) if s.name == 'residue' else s)


def gate_verdict(summary: pd.DataFrame) -> dict:
    """候选路径在每个分组里总体 AP 是否不逊于仅序列窗口对照。"""
    verdicts = {}
    for (group, residue), g in summary.groupby(['group', 'residue']):
        base = g[g['variant'] == 'seq_only']['ap_mean']
        if base.empty:
            continue
        base = float(base.iloc[0])
        for _, row in g.iterrows():
            verdicts[f"{group}/{residue}/{row['variant']}"] = {
                'ap': round(float(row['ap_mean']), 4),
                'seq_only_ap': round(base, 4),
                'pass': bool(row['variant'] == 'seq_only' or row['ap_mean'] >= base),
            }
    return verdicts


def paired_tests(bench: pd.DataFrame) -> pd.DataFrame:
    from scipy.stats import wilcoxon
    piv = bench.pivot_table(index=['site', 'group', 'residue'], columns='variant', values='ap')
    rows = []
    for (group, res), g in piv.groupby(level=[1, 2]):
        if 'seq_only' not in g.columns:
            continue
        for cand in ('offgraph', 'protein_only'):
            if cand not in g.columns:
                continue
            d = (g[cand] - g['seq_only']).dropna()
            p = float(wilcoxon(d).pvalue) if len(d) > 5 and d.abs().sum() > 0 else float('nan')
            rows.append({'group': group, 'residue': res, 'variant': cand, 'n': len(d),
                         'mean_ap_diff': float(d.mean()), 'wilcoxon_p': p})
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
    tiers = load_tiers()

    # ---------- 自检：旧图位点图内回放 ----------
    old = tiers[tiers['tier'] == 'A']
    lack = old[~old['site_key'].isin(windows)]
    if len(lack):
        windows.update(build_windows_from_total(lack))
    feats_old = load_protein_features(set(old['epsd_id']))
    old = old[old['epsd_id'].isin(feats_old) & old['site_key'].isin(windows)]
    win_o = torch.tensor(np.stack([encode_window(windows[s], FLANK) for s in old['site_key']]), dtype=torch.long)
    feat_o = torch.stack([feats_old[e] for e in old['epsd_id']])
    with torch.no_grad():
        lg_o = score_all(model, embed(model, feat_o.to(device), win_o.to(device)), kin_emb).cpu().numpy()
        in_pos = [site_pos_in.get(s, -1) for s in old['site_key']]
        has_in = [i for i, p in enumerate(in_pos) if p >= 0]
        lg_in = np.full_like(lg_o, np.nan)
        if has_in:
            lg_in[has_in] = score_all(model, site_emb_in[[in_pos[i] for i in has_in]], kin_emb).cpu().numpy()

    name_idx = {n: i for i, n in enumerate(k_names)}
    row_of = {s: i for i, s in enumerate(old['site_key'])}
    pred = pd.read_csv(PRED_PATH, dtype={'site': str}, usecols=['kinase', 'site', 'probability'])
    pred = pred[pred['site'].isin(set(old['site_key']))]

    def replay(mat, label):
        rows = []
        for site, grp in pred.groupby('site'):
            row = mat[row_of[site]]
            if np.isnan(row).all():
                continue
            common = [k for k in grp['kinase'] if k in name_idx]
            if len(common) < 5:
                continue
            cols = [name_idx[k] for k in common]
            ing = grp.set_index('kinase').loc[common, 'probability'].values.astype(float)
            rows.append({'site': site,
                         'spearman': float(spearmanr(ing, row[cols]).correlation),
                         'top5_overlap': len(set(grp.nlargest(5, 'probability')['kinase'])
                                             & {k_names[i] for i in np.argsort(-row)[:5]}) / 5})
        df = pd.DataFrame(rows)
        log.info(f"{label}：位点 {len(df):,}，Spearman 中位 {df['spearman'].median():.3f}，"
                 f"Top5 重叠均值 {df['top5_overlap'].mean():.3f}")
        return df

    anchor = replay(lg_in, '自检（图内表示回放）')
    replay_out = replay(lg_o, '离图表示回放')
    replay_out.to_csv(OUT_DIR / 'eval_replay.csv', index=False)

    # ---------- 验收：B 层观测位点，按 KinoPlex 重叠分组 ----------
    namer = __import__('kinase_names').KinaseNamer.load()
    labels = label_index(tiers, namer)
    bench_sites = tiers[tiers['tier'] == 'B'].copy()
    bench_sites['group'] = np.where(bench_sites['sources'].str.contains('KinoPlex', na=False),
                                    'overlap_kinoplex', 'no_kinoplex')
    bench_sites = bench_sites[bench_sites['site_key'].isin(labels)]
    bench_sites = bench_sites[bench_sites['site_key'].isin(windows)]
    feats_b = load_protein_features(set(bench_sites['epsd_id']))
    bench_sites = bench_sites[bench_sites['epsd_id'].isin(feats_b)].reset_index(drop=True)
    bench_sites['n_label_model_lib'] = [len([k for k in labels[s] if k in name_idx])
                                        for s in bench_sites['site_key']]
    bench_sites = bench_sites[bench_sites['n_label_model_lib'] > 0].reset_index(drop=True)
    log.info(f"验收位点 {len(bench_sites):,}："
             f"重叠 KinoPlex {int(bench_sites['group'].eq('overlap_kinoplex').sum()):,} / "
             f"不重叠 {int(bench_sites['group'].eq('no_kinoplex').sum()):,}")

    results = []
    if len(bench_sites):
        feat_b = torch.stack([feats_b[e] for e in bench_sites['epsd_id']]).to(device)
        win_b = torch.tensor(np.stack([encode_window(windows[s], FLANK) for s in bench_sites['site_key']]),
                             dtype=torch.long).to(device)
        with torch.no_grad():
            variants = {
                'offgraph': embed(model, feat_b, win_b, 'both'),
                'seq_only': model.motif_encoder(win_b),
                'protein_only': model.site_proj(feat_b),
            }
            mats = {k: score_all(model, v, kin_emb).cpu().numpy() for k, v in variants.items()}
        for variant, mat in mats.items():
            m = per_site_metrics(labels, list(bench_sites['site_key']), mat, k_names)
            if m.empty:
                continue
            m['variant'] = variant
            m = m.merge(bench_sites[['site_key', 'residue', 'group', 'sources']]
                        .rename(columns={'site_key': 'site'}), on='site', how='left')
            results.append(m)
    bench = pd.concat(results, ignore_index=True) if results else pd.DataFrame()
    if not bench.empty:
        bench.to_csv(OUT_DIR / 'eval_benchmark.csv', index=False)
        summary = summarize(bench)
        summary.to_csv(OUT_DIR / 'eval_benchmark_summary.csv', index=False)
        verdicts = gate_verdict(summary)
        tests = paired_tests(bench)
        if not tests.empty:
            tests.to_csv(OUT_DIR / 'eval_benchmark_tests.csv', index=False)
    else:
        summary, verdicts, tests = pd.DataFrame(), {}, pd.DataFrame()

    report = [f"# 离图路径重新验收（{datetime.now():%Y-%m-%d %H:%M}）", "",
              "依据 `docs/site_expansion_network_plan.md` §5.4：验收位点来自实验观测标注且不在旧图，"
              "按是否与 KinoPlex 池重叠分组，对照含仅序列窗口与仅蛋白特征路径，候选激酶固定为模型库 "
              f"{len(k_names)} 个。", "",
              f"- 自检（图内表示回放）：{len(anchor):,} 个位点，Spearman 中位 {anchor['spearman'].median():.3f}，"
              f"Top-5 重叠 {anchor['top5_overlap'].mean():.3f}",
              f"- 离图表示回放：{len(replay_out):,} 个位点，Spearman 中位 {replay_out['spearman'].median():.3f}，"
              f"Top-5 重叠 {replay_out['top5_overlap'].mean():.3f}",
              f"- 验收位点：{len(bench_sites):,} 个（B 层观测位点且标注激酶在模型库内）；"
              f"重叠 KinoPlex {int(bench_sites['group'].eq('overlap_kinoplex').sum()) if len(bench_sites) else 0:,}，"
              f"不重叠 {int(bench_sites['group'].eq('no_kinoplex').sum()) if len(bench_sites) else 0:,}；"
              f"每位点标注数均值 {bench_sites['n_label_model_lib'].mean() if len(bench_sites) else 0:.2f}", ""]
    if not summary.empty:
        report.append("| 分组 | 残基 | 位点 | 路径 | 平均 AP | 随机基线 AP | 中位排名 | Hits@5 |")
        report.append("|---|---|---|---|---|---|---|---|")
        for _, r in summary.iterrows():
            report.append(f"| {r['group']} | {r['residue']} | {int(r['n_sites'])} | {r['variant']} | "
                          f"{r['ap_mean']:.3f} | {r['ap_random']:.3f} | {r['median_rank']:.1f} | "
                          f"{r['hits_at_5_rate']:.3f} |")
        report.append("")
        report.append("## Gate 判定（§5.4：候选路径须不逊于仅序列窗口对照）")
        report.append("")
        report.append("| 分组 / 残基 / 路径 | 平均 AP | seq_only AP | 是否通过 |")
        report.append("|---|---|---|---|")
        for key, v in verdicts.items():
            report.append(f"| {key} | {v['ap']:.3f} | {v['seq_only_ap']:.3f} | {'通过' if v['pass'] else '未通过'} |")
        report.append("")
        if not tests.empty:
            report.append("## 配对比较（逐位点 AP 差值，相对仅序列窗口）")
            report.append("")
            report.append("| 分组 | 残基 | 路径 | 位点 | 平均 AP 差值 | Wilcoxon p |")
            report.append("|---|---|---|---|---|---|")
            for _, r in tests.iterrows():
                report.append(f"| {r['group']} | {r['residue']} | {r['variant']} | {int(r['n'])} | "
                              f"{r['mean_ap_diff']:+.3f} | {r['wilcoxon_p']:.2g} |")
            report.append("")
        report.append("说明：`offgraph` 为完整离图路径（site_proj + motif），`seq_only` 只用 31 aa 窗口编码，"
                      "`protein_only` 只用全长蛋白 ESMC；随机基线为每位点标注数/候选数。"
                      "标签来自 EPSD、PSP 与 UniProt MOD_RES 观测注释，未进入旧图训练，也未使用模型输出。")
    else:
        report.append("验收位点为零：B 层观测位点中没有激酶标注落在模型库内，本轮无法判定。")
    (OUT_DIR / 'evaluation_report.md').write_text('\n'.join(report), encoding='utf-8')

    run = {
        'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'spec': 'docs/site_expansion_network_plan.md §5.4',
        'n_kinase': len(k_names),
        'n_anchor_sites': int(len(anchor)),
        'anchor_spearman_median': float(anchor['spearman'].median()) if len(anchor) else None,
        'n_benchmark_sites': int(len(bench_sites)),
        'benchmark_group_sizes': bench_sites['group'].value_counts().to_dict() if len(bench_sites) else {},
        'benchmark_residue': bench_sites['residue'].value_counts().to_dict() if len(bench_sites) else {},
        'gate_verdicts': verdicts,
    }
    (OUT_DIR / 'evaluation_run.json').write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding='utf-8')
    log.info(f"验收完成：{OUT_DIR}；位点 {len(bench_sites):,}")


if __name__ == '__main__':
    main()
