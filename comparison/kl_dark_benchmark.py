#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
KL 暗激酶验证基准（docs/kinase_library_plan.md 的 P5，仿 CoPheeKSA 论文 Fig 3c/3d）。

对每个测试划分激酶：模型给 Table S7 覆盖的位点打分排名，取 top-N，比较
"模型 top 位点 vs 全部候选位点"的 Kinase Library 官方百分位（CoPheeKSA
Supplementary Data 7）分布——预测质量高 ⇔ top 位点在该激酶的 KL 体外 motif
匹配分位上显著更高。全程不依赖任何体内底物注释，补上暗激酶层没有独立评估
手段的短板。

Table S7 按中心 15-mer 匹配到图位点（同一 15-mer 的 KL 分数相同，天然去重）；
激酶列名经 origin_data/kinase_library_kinase_map.csv 翻译到图节点。
评估的是当前 checkpoint 的模型分数；本仓库 12-07 之前的 checkpoint 未接 KL
分支（kl_gate=0），评估无循环性，之后接了 KL 的 checkpoint 用本基准时需注意。

用法（WSL 项目根目录）:
    python3 comparison/kl_dark_benchmark.py [--ckpt model/xxx.pt] \
        [--kl-table origin_data/kinase_library/tableS7_kl_scores.txt] \
        [--top-n 20] [--out comparison/kl_benchmark.csv]

日志保存至 logs/kl_benchmark_<时间戳>.log。
"""

import argparse
import logging
import math
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
for p in (str(PROJECT_ROOT), str(PROJECT_ROOT / 'train')):
    if p not in sys.path:
        sys.path.insert(0, p)

# 先于 compare_with_ksa 配置自己的日志：后者 import 时的 basicConfig 会因此跳过
LOG_PATH = str(PROJECT_ROOT / f"logs/kl_benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_PATH, mode='a', encoding='utf-8'),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger(__name__)

import compare_with_ksa as cmp          # noqa: E402  (依赖上面的日志配置)

KL_MAP = str(PROJECT_ROOT / "origin_data/kinase_library_kinase_map.csv")

# Table S7 结构：5 行 # 注释 + 1 行空行 + 表头（数据从第 9 行起）。
# 列 0-3 为位点标识 / motif / 磷酸残基 / 中心 15-mer（小写中心残基），列 4 起每列一个激酶。
S7_HEADER_ROW = 7


def load_s7_percentiles(path):
    """Table S7 -> (KL 激酶列名列表, {15-mer: 百分位数组 [n_kinase]})。"""
    with open(path, encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i == S7_HEADER_ROW:
                cols = line.rstrip('\r\n').split('\t')
                break
        else:
            raise ValueError(f"{path}: 前 {S7_HEADER_ROW + 1} 行内找不到表头")
    kinases = cols[4:]
    df = pd.read_csv(path, sep='\t', skiprows=S7_HEADER_ROW + 1, header=None,
                     usecols=[3] + list(range(4, len(cols))), low_memory=False)
    df.columns = ['mer'] + kinases
    df['mer'] = df['mer'].astype(str).str.strip().str.upper()
    df = df.drop_duplicates('mer')
    arr = df[kinases].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
    table = dict(zip(df['mer'], arr))
    log.info(f"Table S7: {len(kinases)} 个激酶列，{len(table)} 个唯一 15-mer")
    return kinases, table


def welch_t(a, b):
    """top 组 vs 全部组的 Welch t；样本不足返回 nan。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or len(b) < 2:
        return float('nan')
    va, vb = a.var(ddof=1), b.var(ddof=1)
    den = va / len(a) + vb / len(b)
    return (a.mean() - b.mean()) / math.sqrt(den) if den > 0 else float('nan')


def two_sided_p(t):
    """正态近似的双侧 p 值（top 组 n=top_n、全部组 n≈千级，近似可用）。"""
    return math.erfc(abs(t) / math.sqrt(2)) if t == t else float('nan')


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', default=cmp.DEFAULT_CKPT)
    ap.add_argument('--kl-table', default=str(PROJECT_ROOT / 'origin_data/kinase_library/tableS7_kl_scores.txt'))
    ap.add_argument('--kinase-map', default=KL_MAP)
    ap.add_argument('--top-n', type=int, default=20, help='每个激酶取模型 top-N 位点')
    ap.add_argument('--out', default='comparison/kl_benchmark.csv')
    args = ap.parse_args()
    if not os.path.exists(args.ckpt):
        log.error(f"checkpoint 不存在: {args.ckpt}")
        sys.exit(1)
    if not os.path.exists(args.kl_table):
        log.error(f"Table S7 不存在: {args.kl_table}")
        sys.exit(1)
    log.info(f"日志文件: {LOG_PATH}")

    log.info("步骤1: 复现训练协议并加载模型")
    train_data, dims, family_group_map, retrieval_log, split = cmp.build_protocol()
    model = cmp.load_model(args.ckpt, dims, family_group_map, retrieval_log)
    model.kl_profile = cmp.load_kl_profile()
    model.struct_access = cmp.load_struct_access()
    kinase_names = list(train_data['kinase'].node_names)
    num_site = train_data['site'].x.size(0)
    site_mers = cmp.window_to_mers(getattr(train_data['site'], 'window', None))
    if site_mers is None:
        log.error("图上没有位点窗口，无法按 15-mer 匹配 Table S7")
        sys.exit(1)
    test_idx = [int(k) for k in np.asarray(split['test_k']).ravel()]

    log.info("步骤2: Table S7 官方百分位")
    s7_kinases, s7_table = load_s7_percentiles(args.kl_table)
    kmap = pd.read_csv(args.kinase_map)
    kl_to_node = {str(k): str(m) for k, m in zip(kmap['kl_name'], kmap['model']) if pd.notna(m)}
    node_to_col = {}
    for col, kl in enumerate(s7_kinases):
        node = kl_to_node.get(kl)
        if node in kinase_names:
            node_to_col[kinase_names.index(node)] = col
    test_covered = sum(1 for k in test_idx if k in node_to_col)
    log.info(f"S7 激酶列可映射到图: {len(node_to_col)} 个节点；测试划分激酶覆盖 {test_covered}/{len(test_idx)}")

    # 图位点 -> S7 的百分位向量（按 15-mer 精确匹配；含中心残基与填充约定）
    site_row = {s: s7_table[m] for s, m in enumerate(site_mers) if m in s7_table}
    covered = sorted(site_row)
    log.info(f"图内位点与 S7 匹配: {len(covered)}/{num_site}")
    if not covered:
        log.error("没有图位点能匹配 Table S7，检查 15-mer 约定")
        sys.exit(1)
    pct_all = np.array([site_row[s] for s in covered])

    log.info(f"步骤3: 逐激酶打分与 top-{args.top_n} 百分位对比")
    rows = []
    for kidx in test_idx:
        name = kinase_names[kidx]
        col = node_to_col.get(kidx)
        if col is None:
            rows.append(dict(kinase=name, layer='test', in_kl=False))
            continue
        df = pd.DataFrame({'kinase_idx': kidx, 'site_idx': covered})
        preds = cmp.score_samples(model, train_data, df)
        top = np.argsort(-preds)[:args.top_n]
        top_pct = pct_all[top, col]
        all_pct = pct_all[:, col]
        ok = ~np.isnan(top_pct)
        t = welch_t(top_pct[ok], all_pct)
        rows.append(dict(
            kinase=name, layer='test', in_kl=True,
            n_covered=len(covered), n_top_valid=int(ok.sum()),
            top_mean_pct=float(np.nanmean(top_pct)) if ok.any() else np.nan,
            all_mean_pct=float(np.nanmean(all_pct)),
            top_median_pct=float(np.nanmedian(top_pct)) if ok.any() else np.nan,
            top_gt90=float(np.mean(top_pct[ok] > 90)) if ok.any() else np.nan,
            all_gt90=float(np.mean(all_pct > 90)),
            welch_t=t, p_norm=two_sided_p(t),
        ))
    out = pd.DataFrame(rows)
    in_kl = out[out.in_kl]
    log.info(f"==== 测试划分激酶：模型 top-{args.top_n} 位点的 KL 官方百分位 vs 全部候选 ===")
    log.info(f"KL 覆盖 {len(in_kl)}/{len(out)} 个测试激酶，每个候选集 {len(covered)} 个位点")
    if len(in_kl):
        d = in_kl.top_mean_pct - in_kl.all_mean_pct
        log.info(f"逐激酶均值差(top-全部): 均值 {d.mean():+.1f}，中位 {d.median():+.1f}，"
                 f"top 更高的激酶 {(d > 0).sum()}/{len(d)}")
        t_all = welch_t(in_kl.top_mean_pct, in_kl.all_mean_pct)
        log.info(f"配对 t={t_all:+.2f}（正态近似 p={two_sided_p(t_all):.2g}）")
        log.info(f"top>90 分位占比: 均值 {in_kl.top_gt90.mean():.2f} vs 全部候选 {in_kl.all_gt90.mean():.2f}")
        for r in in_kl.sort_values('top_median_pct', ascending=False).itertuples(index=False):
            log.info(f"  {r.kinase:8s} top均值 {r.top_mean_pct:6.1f} vs 全部 {r.all_mean_pct:6.1f}"
                     f" | top>90 {r.top_gt90:.2f} vs {r.all_gt90:.2f} | t={r.welch_t:+.1f}")
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    out.to_csv(args.out, index=False)
    log.info(f"结果已保存: {args.out}")


if __name__ == '__main__':
    main()
