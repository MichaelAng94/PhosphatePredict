#!/usr/bin/env python3
"""
aging_analysis_step3_comprehensive.py - 衰老相关激酶-底物综合评分（Step 3）

消费 step2 的 GEO 衰老数据集基因~年龄相关性结果，为预测的激酶-底物对
打分，输出高信心「衰老相关激酶-底物对」。

输入:
  prediction/kinase_substrate_predictions.csv       模型预测（kinase, site, probability）
  origin_data/mapping_epsd_to_gene.csv             EPSD → 基因符号
  aging_analysis/geo/data/{GSE}_age_correlation.csv step2 结果
  aging_analysis/geo/geo_priority_ids.txt            数据集白名单

输出（均在 aging_analysis/step3_results/）:
  kinase_substrate_aging_scores.csv   对级全量评分（含各组 r_prod/sig 明细列）
  high_confidence_aging_pairs.csv      高信心对（组织级门槛，排除自磷酸化）
  high_confidence_strict.csv           严格高信心（核心层+中间层，至少3组支持）
  high_confidence_candidate_pool.csv   长尾候选池（仅2组支持）
  all_autophos_pairs.csv              自磷酸化对（kinase==substrate，全量）
  anchor_calibration.csv               p53 底物对（底物∈p53 靶集宽口径）
  aging_core_pairs.csv                 衰老核心基因集交集对（排除自磷酸化）
  conflict_pairs.csv                   组织代表方向不一致的非自磷酸化对
  gtex_check.csv                       高信心对的 GTEx 独立共表达证据
  step3_report.md                      计数与指标摘要
  logs/step3_*.log                     运行日志

用法（WSL 项目根目录）:
  python aging_analysis/aging_analysis_step3_comprehensive.py

评分: total = W_MAG × tanh(Σ|r_prod|) + W_SUP × n_supported + W_CON × consistency
  r_prod     = r_kinase × r_substrate（组内，双 FDR 显著才计入）
  n_supported= r_prod 非空的组数；consistency = 同向组占比
"""

import logging
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from data_prep.kinase_names import KinaseNamer

PRED_FILE = PROJECT_ROOT / 'prediction/kinase_substrate_predictions.csv'
MAPPING_FILE = PROJECT_ROOT / 'origin_data/mapping_epsd_to_gene.csv'
GEO_DATA_DIR = PROJECT_ROOT / 'aging_analysis/geo/data'
IDS_FILE = PROJECT_ROOT / 'aging_analysis/geo/geo_priority_ids.txt'
GTEX_FILES = [
    PROJECT_ROOT / 'aging_analysis/gtex/gtex_correlation_results.csv',
    PROJECT_ROOT / 'aging_analysis/gtex/gtex_correlation_results_extra.csv',
]
RESULT_DIR = PROJECT_ROOT / 'aging_analysis/step3_results'
LOG_DIR = RESULT_DIR / 'logs'

MIN_PROB = 0.5
W_MAG, W_SUP, W_CON = 1.0, 0.5, 1.0
HIGH_CONF_MIN_TISSUES = 2
HIGH_CONF_MIN_CONSISTENCY = 0.7

# GSE61260 列序假设未定论（step2 计划 §2），v1 评分排除
EXCLUDED_DATASETS = {'GSE61260'}

# 数据集 → 组织（step2 计划 §1 组织口径；同一组织多个数据集在组织级计数中算 1 个来源）
# 组织标签以 SOFT series 元数据为准：GSE5086=rectus abdominis、GSE38718=biceps brachii、
# GSE28422=vastus lateralis 均为骨骼肌（2026-12-26 核验），脑只有 GSE71620 一个数据集
TISSUE_OF_DATASET = {
    'GSE5086': 'muscle', 'GSE164471': 'muscle', 'GSE58137': 'blood',
    'GSE18876': 'skin', 'GSE61260': 'liver', 'GSE193141': 'blood',
    'GSE65219': 'blood', 'GSE71620': 'brain', 'GSE107037': 'liver',
    'GSE47881': 'muscle', 'GSE25941': 'muscle', 'GSE69832': 'blood',
    'GSE141255': 'intestine', 'GSE182338': 'breast', 'GSE136344': 'muscle',
    'GSE38718': 'muscle', 'GSE1428': 'muscle', 'GSE674': 'muscle',
    'GSE28422': 'muscle', 'GSE96749': 'kidney', 'GSE96750': 'kidney',
}

# GTEx 组织（tissueSiteDetailId）→ step3 组织类；Brain_ 前缀全部映射 brain
GTEX_TISSUE_MAP = {
    'Muscle_Skeletal': 'muscle',
    'Whole_Blood': 'blood',
    'Cells_EBV-transformed_lymphocytes': 'blood',
    'Skin_Not_Sun_Exposed_Suprapubic': 'skin',
    'Skin_Sun_Exposed_Lower_leg': 'skin',
    'Liver': 'liver',
    'Small_Intestine_Terminal_Ileum': 'intestine',
    'Colon_Sigmoid': 'intestine',
    'Colon_Transverse': 'intestine',
    'Breast_Mammary_Tissue': 'breast',
    'Kidney_Cortex': 'kidney',
}

# p53 调节激酶 → 肝脏衰老 p53 靶底物（step2 结果解读）：已知激酶-底物锚点
ANCHOR_KINASES = ['ATM', 'ATR', 'CHEK1', 'CHEK2']
ANCHOR_SUBSTRATES = ['DDB2', 'EDA2R', 'AEN', 'PERP', 'CDKN1A', 'CDKN2B', 'BAX']
# ≥6 数据集方向全一致基因（step2 结果解读）
AGING_CORE_GENES = {
    'TGFBR3', 'MGST1', 'CD163', 'ZNF32', 'SLC16A6', 'MTX2', 'CENPV', 'CDKN1A',
    'WDR12', 'VSIG4', 'USMG5', 'STRADB', 'SCN4B', 'PTGES2', 'MS4A4A', 'LPP',
    'LEPR', 'HOXB2', 'HIST1H3E', 'FAM171A1', 'F13A1', 'CP', 'CISD1',
}

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
)


def load_step2_results():
    """白名单内逐数据集读 {GSE}_age_correlation.csv，返回 [(dataset, tissue, gene->(r, sig))]。"""
    with IDS_FILE.open(encoding='utf-8-sig') as f:
        ids = [line.split('#', 1)[0].strip().upper() for line in f]
    ids = [g for g in ids if re.fullmatch(r'GSE\d+', g) and g not in EXCLUDED_DATASETS]
    groups = []
    for gse_id in ids:
        path = GEO_DATA_DIR / f'{gse_id}_age_correlation.csv'
        if not path.exists():
            logging.warning("step2 结果缺失: %s", path.name)
            continue
        df = pd.read_csv(path)
        tissue_col = df['tissue'].astype(str) if 'tissue' in df.columns \
            else pd.Series('whole_series', index=df.index)
        for tissue in tissue_col.dropna().unique():
            sub = df[tissue_col == tissue]
            sub = sub.drop_duplicates(subset=['gene'])
            lookup = dict(zip(sub['gene'], zip(sub['spearman_r'],
                                               sub['significant'].astype(bool))))
            groups.append((gse_id, tissue, lookup))
    n_ds = len({g[0] for g in groups})
    logging.info("step2 组: %d（数据集 %d 个，白名单 %d，排除 %s）",
                 len(groups), n_ds, len(ids), ','.join(sorted(EXCLUDED_DATASETS)))
    return groups


def score_pairs(pred_df, epsd_to_gene, groups):
    pred_df = pred_df.copy()
    pred_df['substrate_gene'] = pred_df['epsd_id'].map(epsd_to_gene)
    pred_df = pred_df.dropna(subset=['substrate_gene'])
    pred_df = pred_df.drop_duplicates(subset=['kinase', 'site'])
    logging.info("可评分对: %d", len(pred_df))

    group_keys = [f'{ds}|{tissue}' for ds, tissue, _ in groups]
    lookups = [g[2] for g in groups]
    group_tissues = [TISSUE_OF_DATASET.get(ds, ds) for ds, _, _ in groups]
    out_rows = []
    for row in pred_df.itertuples(index=False):
        kin, sub = row.kinase, row.substrate_gene
        n_sup, n_con, n_same = 0, 0, 0
        sum_abs, sum_r = 0.0, 0.0
        tissue_r = {}
        rec = {
            'kinase': kin,
            'site': row.site,
            'substrate_gene': sub,
            'probability': row.probability,
        }
        for key, tissue_name, lookup in zip(group_keys, group_tissues, lookups):
            kr = lookup.get(kin)
            sr = lookup.get(sub)
            r_prod, sig = np.nan, False
            if (kr is not None and sr is not None and kr[1] and sr[1]
                    and pd.notna(kr[0]) and pd.notna(sr[0])):
                r_prod = kr[0] * sr[0]
                sig = True
                n_sup += 1
                sum_abs += abs(r_prod)
                sum_r += r_prod
                if r_prod > 0:
                    n_same += 1
                else:
                    n_con += 1
                prev = tissue_r.get(tissue_name)
                if prev is None or abs(r_prod) > abs(prev):
                    tissue_r[tissue_name] = r_prod
            rec[f'r_prod::{key}'] = r_prod
            rec[f'sig::{key}'] = sig
        n_sup_t = len(tissue_r)
        n_same_t = sum(1 for v in tissue_r.values() if v > 0)
        rec['n_supported'] = n_sup
        rec['n_conflict'] = n_con
        rec['consistency'] = (n_same / n_sup) if n_sup else 0.0
        rec['mean_r_prod'] = (sum_r / n_sup) if n_sup else 0.0
        rec['n_supported_tissue'] = n_sup_t
        rec['consistency_tissue'] = (n_same_t / n_sup_t) if n_sup_t else 0.0
        rec['total_score'] = (
            W_MAG * np.tanh(sum_abs) + W_SUP * n_sup + W_CON * rec['consistency'])
        out_rows.append(rec)
    score_df = pd.DataFrame(out_rows)
    score_df['in_aging_core'] = score_df['substrate_gene'].isin(AGING_CORE_GENES)
    score_df['is_self'] = score_df['kinase'] == score_df['substrate_gene']
    score_df['is_anchor'] = (score_df['kinase'].isin(ANCHOR_KINASES)
                             & score_df['substrate_gene'].isin(ANCHOR_SUBSTRATES))
    logging.info("评分完成: %d 对，supported(≥1 组): %d",
                 len(score_df), int((score_df['n_supported'] > 0).sum()))
    return score_df


def attach_gtex_evidence(high_conf, epsd_to_gene, namer):
    """GTEx 共表达校验层（§7.1）：为高信心对补 GTEx 正常组织 r/p 证据列。

    独立证据列，不并入 total_score。GTEx 行为预测对×位点×组织展开（主结果前 30 组织
    + extra 其余 20 组织），接入时按 激酶-底物基因-组织类 聚合，亚组织 r/p_adj 取中位数。
    追加报告节行；GTEx 输入全部缺失时返回 None，主流程照常。
    """
    files = [p for p in GTEX_FILES if p.exists()]
    if not files:
        logging.warning("GTEx 校验输入缺失，跳过")
        return None
    gtex = pd.concat([pd.read_csv(p) for p in files], ignore_index=True)
    logging.info("GTEx 输入: %s", ', '.join(p.name for p in files))
    n_rows = len(gtex)
    gtex['tissue_class'] = gtex['tissue'].map(
        lambda t: 'brain' if str(t).startswith('Brain_') else GTEX_TISSUE_MAP.get(t))
    n_unmapped = int(gtex['tissue_class'].isna().sum())
    gtex = gtex.dropna(subset=['tissue_class'])
    gtex['substrate_gene'] = gtex['substrate_epsd'].map(epsd_to_gene)
    pair_tissue = (gtex.dropna(subset=['substrate_gene'])
                   .groupby(['kinase', 'substrate_gene', 'tissue_class'], as_index=False)
                   .agg(correlation=('correlation', 'median'),
                        p_value_adj=('p_value_adj', 'median')))

    r_pivot = pair_tissue.pivot_table(
        index=['kinase', 'substrate_gene'], columns='tissue_class',
        values='correlation', aggfunc='first')
    p_pivot = pair_tissue.pivot_table(
        index=['kinase', 'substrate_gene'], columns='tissue_class',
        values='p_value_adj', aggfunc='first')
    r_pivot.columns = [f'gtex_r::{c}' for c in r_pivot.columns]
    p_pivot.columns = [f'gtex_p::{c}' for c in p_pivot.columns]
    logging.info("GTEx: %d 行 → 组织类映射 %d（未映射 %d）→ 激酶-基因-组织单元 %d（对 %d）",
                 n_rows, n_rows - n_unmapped, n_unmapped,
                 len(pair_tissue), len(r_pivot))

    out = high_conf.copy()
    kmap = {k: namer.canonical(k) for k in out['kinase'].unique()}
    n_alias = sum(1 for k, v in kmap.items() if v != k)
    out['kinase_c'] = out['kinase'].map(kmap)
    out = out.merge(r_pivot.join(p_pivot),
                    left_on=['kinase_c', 'substrate_gene'],
                    right_index=True, how='left')

    r_cols = [c for c in out.columns if c.startswith('gtex_r::')]
    out['n_gtex_tissue'] = out[r_cols].notna().sum(axis=1)
    out['gtex_r_median'] = out[r_cols].median(axis=1)
    ds_of = {c: c.split('::', 1)[1].split('|', 1)[0]
             for c in out.columns if c.startswith('r_prod::')}
    geo_cols = list(ds_of)
    def _overlap(row):
        geo = {TISSUE_OF_DATASET[ds_of[c]] for c in geo_cols if pd.notna(row[c])}
        gtex = {c.split('::', 1)[1] for c in r_cols if pd.notna(row[c])}
        return len(geo & gtex)
    out['n_geo_gtex_overlap'] = out.apply(_overlap, axis=1)
    keep = ['kinase', 'site', 'substrate_gene', 'probability',
            'n_supported_tissue', 'consistency_tissue', 'total_score',
            'n_gtex_tissue', 'gtex_r_median', 'n_geo_gtex_overlap'] \
        + r_cols + list(p_pivot.columns)
    out[keep].sort_values('total_score', ascending=False).to_csv(
        RESULT_DIR / 'gtex_check.csv', index=False)

    n_pair = len(out)
    n_hit = int((out['n_gtex_tissue'] > 0).sum())
    n_ov = int((out['n_geo_gtex_overlap'] > 0).sum())
    rvals = out[r_cols].stack()
    lines = [
        "",
        "## GTEx 共表达校验（§7.1，独立证据列）",
        "",
        f"- 输入行: {n_rows}（组织类映射 {n_rows - n_unmapped}，未映射 {n_unmapped}）",
        f"- 高信心对 {n_pair} 中 GTEx 有 r 值: {n_hit}（{n_hit / n_pair:.1%}）",
        f"- GEO 证据组织与 GTEx 有值组织存在交集的对: {n_ov}（{n_ov / n_pair:.1%}）",
        f"- GTEx r 分布: 中位 {rvals.median():.3f}，正值占比 {float((rvals > 0).mean()):.1%}",
        f"- 激酶名对齐: 规范化 {n_alias} 个别名；明细见 gtex_check.csv",
        "",
    ]
    return lines


def write_outputs(score_df, epsd_to_gene, namer):
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    score_df.sort_values('total_score', ascending=False).to_csv(
        RESULT_DIR / 'kinase_substrate_aging_scores.csv', index=False)

    cross = score_df[~score_df['is_self']]
    self_df = score_df[score_df['is_self']]
    high_conf = cross[(cross['n_supported_tissue'] >= HIGH_CONF_MIN_TISSUES)
                      & (cross['consistency_tissue'] >= HIGH_CONF_MIN_CONSISTENCY)]
    strict_conf = high_conf[high_conf['n_supported'] >= 3]
    candidate_pool = high_conf[high_conf['n_supported'] < 3]
    conflicts = cross[(cross['n_supported_tissue'] >= HIGH_CONF_MIN_TISSUES)
                      & (cross['n_conflict'] > 0)
                      & (cross['consistency_tissue'] < 1)]
    gtex_lines = attach_gtex_evidence(high_conf, epsd_to_gene, namer)
    high_conf.sort_values('total_score', ascending=False).to_csv(
        RESULT_DIR / 'high_confidence_aging_pairs.csv', index=False)
    strict_conf.sort_values(
        ['n_supported_tissue', 'n_conflict', 'n_supported', 'total_score'],
        ascending=[False, True, False, False],
    ).to_csv(RESULT_DIR / 'high_confidence_strict.csv', index=False)
    candidate_pool.sort_values('total_score', ascending=False).to_csv(
        RESULT_DIR / 'high_confidence_candidate_pool.csv', index=False)
    conflicts.sort_values(
        ['n_supported_tissue', 'n_conflict', 'n_supported', 'total_score'],
        ascending=[False, False, False, False],
    ).to_csv(RESULT_DIR / 'conflict_pairs.csv', index=False)
    self_df.sort_values('total_score', ascending=False).to_csv(
        RESULT_DIR / 'all_autophos_pairs.csv', index=False)

    anchors = score_df[score_df['substrate_gene'].isin(ANCHOR_SUBSTRATES)].sort_values(
        'total_score', ascending=False)
    anchors.to_csv(RESULT_DIR / 'anchor_calibration.csv', index=False)

    core_pairs = cross[cross['in_aging_core']
                       & (cross['n_supported'] > 0)].sort_values(
        'total_score', ascending=False)
    core_pairs.to_csv(RESULT_DIR / 'aging_core_pairs.csv', index=False)

    n_total = len(score_df)
    n_sup1 = int((score_df['n_supported'] >= 1).sum())
    n_hc = len(high_conf)
    n_self_hc = int((self_df['n_supported_tissue'] >= HIGH_CONF_MIN_TISSUES).sum())
    n_anchor_sub = len(anchors)
    n_anchor_sup = int((anchors['n_supported'] >= 1).sum())
    anchor_top = anchors.head(5)[['kinase', 'substrate_gene', 'probability',
                                  'n_supported', 'total_score']] if n_anchor_sub else None
    n_groups = score_df.filter(regex=r'^r_prod::').shape[1]
    n_self = int(score_df['is_self'].sum())
    n_self_sup = int((score_df['is_self'] & (score_df['n_supported'] >= 1)).sum())
    ds_names = sorted({c.split('::', 1)[1].split('|', 1)[0]
                       for c in score_df.columns if c.startswith('r_prod::')})

    lines = [
        "# Step3 衰老相关激酶-底物评分报告",
        "",
        f"- 评分对数: {n_total}",
        f"- supported（≥1 组双显著）: {n_sup1}",
        f"- 自磷酸化对（kinase==substrate）: {n_self}，其中 supported≥1: {n_self_sup}；已隔离至 all_autophos_pairs.csv",
        f"- 高信心对（n_supported_tissue≥{HIGH_CONF_MIN_TISSUES} 且 consistency_tissue≥{HIGH_CONF_MIN_CONSISTENCY}，排除自磷酸化）: {n_hc}",
        f"- 严格高信心（核心+中间层，n_supported≥3）: {len(strict_conf)}；长尾候选池（仅2组支持）: {len(candidate_pool)}",
        f"- 组织方向冲突对（≥2组织、n_conflict>0且consistency_tissue<1）: {len(conflicts)}；见 conflict_pairs.csv",
        f"- 自磷酸化达到组织门槛（n_supported_tissue≥{HIGH_CONF_MIN_TISSUES}）: {n_self_hc}",
        f"- 组数: {n_groups}（数据集 {len(ds_names)} 个: {', '.join(ds_names)}）",
        f"- p53 底物对（底物∈p53 靶集，宽口径）: {n_anchor_sub}，其中 supported≥1: {n_anchor_sup}",
        f"- 衰老核心基因集交集对（supported≥1）: {len(core_pairs)}",
        f"- 评分权重: W_MAG={W_MAG}, W_SUP={W_SUP}, W_CON={W_CON}",
        "",
        "评分公式: total = W_MAG × tanh(Σ|r_prod|) + W_SUP × n_supported + W_CON × consistency",
        "",
        "## Top 20 对（排除自磷酸化）",
        "",
    ]
    top = cross.sort_values('total_score', ascending=False).head(20)
    lines.append(top[['kinase', 'site', 'substrate_gene', 'probability',
                      'n_supported', 'n_supported_tissue', 'n_conflict',
                      'consistency', 'total_score']].to_string(index=False))
    if anchor_top is not None:
        lines.extend([
            "",
            "## p53 底物对 Top 5（宽口径锚点校准）",
            "",
            anchor_top.to_string(index=False),
        ])
    if gtex_lines:
        lines.extend(gtex_lines)
    (RESULT_DIR / 'step3_report.md').write_text('\n'.join(lines), encoding='utf-8')
    logging.info("评分对 %d，高信心(跨基因+组织级) %d，自磷酸化组织级达标 %d，p53 底物对 %d（supported %d）",
                 n_total, n_hc, n_self_hc, n_anchor_sub, n_anchor_sup)


def main():
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_path = LOG_DIR / f'step3_{datetime.now():%Y%m%d_%H%M%S}.log'
    file_handler = logging.FileHandler(log_path, encoding='utf-8')
    file_handler.setFormatter(logging.Formatter(
        '%(asctime)s [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
    logging.getLogger().addHandler(file_handler)
    logging.info("项目根目录: %s", PROJECT_ROOT)
    logging.info("日志文件: %s", log_path)

    pred_df = pd.read_csv(PRED_FILE)
    pred_df = pred_df[pred_df['probability'] >= MIN_PROB].copy()
    pred_df['epsd_id'] = pred_df['site'].astype(str).str.replace(
        r'_[STY]\d+$', '', regex=True)
    logging.info("预测对: %d（probability >= %.2f）", len(pred_df), MIN_PROB)

    mapping = pd.read_csv(MAPPING_FILE, dtype=str)
    epsd_to_gene = dict(zip(mapping['epsd_id'].str.strip(),
                            mapping['gene_symbol'].str.strip()))
    logging.info("EPSD → 基因映射: %d 条", len(epsd_to_gene))

    groups = load_step2_results()
    score_df = score_pairs(pred_df, epsd_to_gene, groups)
    namer = KinaseNamer.load()
    write_outputs(score_df, epsd_to_gene, namer)
    logging.info("Step3 完成")


if __name__ == '__main__':
    main()
