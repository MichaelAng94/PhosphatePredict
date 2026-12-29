"""GTEx 组织扩展跑批（step3 §7.5-1）：补算 step1 前 30 组织之外剩余 20 个组织的表达相关性。

复用 aging_analysis_step1_gtex.py 的读取与相关计算函数，映射表读 step1 已缓存的 CSV，
输出 gtex_correlation_results_extra.csv，由 step3 与主结果一并读取。
"""

import importlib.util
import logging
import os
import sys
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    'gtex_step1', os.path.join(HERE, 'aging_analysis_step1_gtex.py'))
gtex_step1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gtex_step1)

EXPR_DIR = os.path.join(
    PROJECT_ROOT, 'origin_data/expression_matrices/GTEx_Analysis_v11_eQTL_expression_matrices')
DATA_DIR = os.path.join(HERE, 'data')
LOG_DIR = os.path.join(HERE, 'logs')
OUTPUT_FILE = os.path.join(HERE, 'gtex_correlation_results_extra.csv')

# step1 主结果按文件名排序只取前 30 个（止于 Heart_Left_Ventricle），以下为其余 20 个
EXTRA_TISSUES = [
    'Kidney_Cortex', 'Liver', 'Lung', 'Minor_Salivary_Gland', 'Muscle_Skeletal',
    'Nerve_Tibial', 'Ovary', 'Pancreas', 'Pituitary', 'Prostate',
    'Skin_Not_Sun_Exposed_Suprapubic', 'Skin_Sun_Exposed_Lower_leg',
    'Small_Intestine_Terminal_Ileum', 'Spleen', 'Stomach', 'Testis',
    'Thyroid', 'Uterus', 'Vagina', 'Whole_Blood',
]


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, f'gtex_extra_{datetime.now():%Y%m%d_%H%M%S}.log')
    handler = logging.FileHandler(log_path, encoding='utf-8')
    handler.setFormatter(logging.Formatter(
        '%(asctime)s [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
    logging.getLogger().addHandler(handler)
    logging.info("日志文件: %s", log_path)

    kinase_map = pd.read_csv(os.path.join(DATA_DIR, 'kinase_gencode_mapping.csv'), dtype=str)
    kinase_gencode_map = dict(zip(kinase_map['kinase'], kinase_map['gencode_id']))
    substrate_map = pd.read_csv(
        os.path.join(DATA_DIR, 'substrate_gencode_mapping.csv'), dtype=str, keep_default_na=False)
    substrate_gencode_map = dict(zip(substrate_map['epsd_id'], substrate_map['ensg_id']))
    logging.info("复用映射: 激酶 %d，底物 %d", len(kinase_gencode_map), len(substrate_gencode_map))

    epsd_to_ensp, _ = gtex_step1.load_substrate_mapping()
    ks_pairs = gtex_step1.build_ks_pairs_from_predictions(
        os.path.join(PROJECT_ROOT, 'prediction/kinase_substrate_predictions.csv'),
        epsd_to_ensp, top_k=100000)
    if not ks_pairs:
        sys.exit("错误: 没有构建出任何对")

    gencode_ids = set()
    for pair in ks_pairs:
        kg = kinase_gencode_map.get(pair['kinase'], '')
        sg = substrate_gencode_map.get(pair['substrate_epsd'], '')
        if kg:
            gencode_ids.add(kg)
        if sg:
            gencode_ids.add(sg)
    gencode_ids = sorted(gencode_ids)
    logging.info("需要提取 %d 个基因", len(gencode_ids))

    expr_df, _ = gtex_step1.load_local_gtex_expression(
        gencode_ids,
        data_dir=EXPR_DIR,
        output_dir=os.path.join(DATA_DIR, 'extra'),
        max_tissues=len(EXTRA_TISSUES),
        tissues=EXTRA_TISSUES,
    )
    if expr_df is None:
        sys.exit("错误: 表达数据读取失败")

    results = gtex_step1.calculate_correlations(
        expr_df, ks_pairs, kinase_gencode_map, substrate_gencode_map)
    if results.empty:
        sys.exit("错误: 没有成功计算任何相关性")

    results.to_csv(OUTPUT_FILE, index=False)
    logging.info("结果已保存: %s，形状 %s，显著 %d",
                 OUTPUT_FILE, results.shape, int(results['significant'].sum()))


if __name__ == '__main__':
    main()
