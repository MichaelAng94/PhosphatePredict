"""p53 锚点低阈值校准（step3 §7.5-2）。

MIN_PROB=0.5 下 anchor_calibration.csv 为空（40 个候选对最高 probability 0.32），
本脚本对 4 个 p53 上游激酶 × 7 个 p53 靶底物的全部预测对（不分概率阈值）单独评分，
判断在 GEO 证据层面是否存在可校准对象。只复用 step3 的评分函数，不改 step3 输出。
"""

import importlib.util
import logging
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd

spec = importlib.util.spec_from_file_location(
    'step3', os.path.join(PROJECT_ROOT, 'aging_analysis/aging_analysis_step3_comprehensive.py'))
step3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step3)

OUTPUT_FILE = step3.RESULT_DIR / 'anchor_calibration_lowprob.csv'


def main():
    step3.RESULT_DIR.mkdir(parents=True, exist_ok=True)
    mapping = pd.read_csv(step3.MAPPING_FILE, dtype=str)
    epsd_to_gene = dict(zip(mapping['epsd_id'].str.strip(), mapping['gene_symbol'].str.strip()))

    pred = pd.read_csv(step3.PRED_FILE)
    pred['epsd_id'] = pred['site'].astype(str).str.replace(r'_[STY]\d+$', '', regex=True)
    pred['substrate_gene'] = pred['epsd_id'].map(epsd_to_gene)
    anchor = pred[pred['kinase'].isin(step3.ANCHOR_KINASES)
                  & pred['substrate_gene'].isin(step3.ANCHOR_SUBSTRATES)].copy()
    logging.info("锚点候选对（全部概率）: %d", len(anchor))

    groups = step3.load_step2_results()
    score_df = step3.score_pairs(anchor, epsd_to_gene, groups)
    cols = ['kinase', 'site', 'substrate_gene', 'probability', 'n_supported',
            'n_supported_tissue', 'n_conflict', 'consistency_tissue', 'total_score']
    score_df = score_df[cols].sort_values('probability', ascending=False)
    score_df.to_csv(OUTPUT_FILE, index=False)
    logging.info("已保存: %s", OUTPUT_FILE)

    for thr in (0.5, 0.3, 0.2, 0.1, 0.0):
        sub = score_df[score_df['probability'] >= thr]
        logging.info("probability>=%.1f: 对 %d，supported>=1 %d，覆盖>=2组织 %d",
                     thr, len(sub), int((sub['n_supported'] >= 1).sum()),
                     int((sub['n_supported_tissue'] >= 2).sum()))
    logging.info("逐对结果:\n%s", score_df[[
        'kinase', 'site', 'substrate_gene', 'probability',
        'n_supported', 'n_supported_tissue', 'consistency_tissue']].to_string(index=False))


if __name__ == '__main__':
    main()
