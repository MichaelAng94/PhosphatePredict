"""扩展层语境覆盖补充运行（step3 补充）：用扩展边中未评分的对按现行口径补算 GEO 衰老一致性评分。

评分参数与 aging_analysis_step3_comprehensive.py 完全一致（同一组 step2 结果、同一权重），
输出 kinase_substrate_aging_scores_ext.csv，不覆盖现有评分与高信心名单。
"""

import importlib.util
import logging
import os
import sys
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    'step3', os.path.join(HERE, 'aging_analysis_step3_comprehensive.py'))
step3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step3)

EDGES_FILE = os.path.join(PROJECT_ROOT, 'network/results/extension_edges.csv.gz')
OLD_SCORES = os.path.join(step3.RESULT_DIR, 'kinase_substrate_aging_scores.csv')
OUTPUT_FILE = os.path.join(step3.RESULT_DIR, 'kinase_substrate_aging_scores_ext.csv')


def build_pred_df():
    edges = pd.read_csv(EDGES_FILE, dtype=str)
    edges = edges[~edges['kinase'].str.startswith('FAMILY_')]
    pred = pd.DataFrame({
        'kinase': edges['kinase'],
        'site': edges['site'],
        'epsd_id': edges['substrate_epsd'],
        'probability': pd.to_numeric(edges['core_probability'], errors='coerce'),
    }).drop_duplicates(subset=['kinase', 'site'])

    old = pd.read_csv(OLD_SCORES, usecols=['kinase', 'site'], dtype=str)
    covered = set(zip(old['kinase'], old['site']))
    pred = pred[[(k, s) not in covered for k, s in zip(pred['kinase'], pred['site'])]]
    logging.info("扩展边对: %d，旧评分已覆盖: %d，待补充: %d",
                 len(covered) + len(pred), len(covered), len(pred))
    return pred


def main():
    log_dir = step3.LOG_DIR
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, f'step3_ext_{datetime.now():%Y%m%d_%H%M%S}.log')
    handler = logging.FileHandler(log_path, encoding='utf-8')
    handler.setFormatter(logging.Formatter(
        '%(asctime)s [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
    logging.getLogger().addHandler(handler)
    logging.info("日志文件: %s", log_path)

    mapping = pd.read_csv(step3.MAPPING_FILE, dtype=str, keep_default_na=False)
    epsd_to_gene = dict(zip(mapping['epsd_id'], mapping['gene_symbol']))
    pred = build_pred_df()
    if pred.empty:
        sys.exit("错误: 没有待补充的对")

    groups = step3.load_step2_results()
    scores = step3.score_pairs(pred, epsd_to_gene, groups)
    scores.to_csv(OUTPUT_FILE, index=False)
    logging.info("结果已保存: %s，%d 对 / %d 可评分，supported(≥1 组) %d，中位总分 %.3f",
                 OUTPUT_FILE, len(pred), len(scores), int((scores['n_supported'] > 0).sum()),
                 float(scores['total_score'].median()))


if __name__ == '__main__':
    main()
