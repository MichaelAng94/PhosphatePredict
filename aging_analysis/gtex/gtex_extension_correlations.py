"""扩展层语境覆盖补充运行（step1 补充）：用扩展边中未覆盖的激酶-底物对重算分组织表达相关性。

口径与 aging_analysis_step1_gtex.py 一致（≥10 完整样本、组织内 BH-FDR、同基因跳过），
复用已缓存的表达矩阵与映射表，输出 gtex_correlation_results_ext.csv，不覆盖旧结果。
"""

import logging
import os
import sys
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, 'data')
LOG_DIR = os.path.join(HERE, 'logs')
EDGES_FILE = os.path.join(PROJECT_ROOT, 'network/results/extension_edges.csv.gz')
OLD_RESULTS = [
    os.path.join(HERE, 'gtex_correlation_results.csv'),
    os.path.join(HERE, 'gtex_correlation_results_extra.csv'),
]
MATRICES = [
    os.path.join(DATA_DIR, 'gtex_expression_matrix.csv'),
    os.path.join(DATA_DIR, 'extra/gtex_expression_matrix.csv'),
]
OUTPUT_FILE = os.path.join(HERE, 'gtex_correlation_results_ext.csv')

OUTPUT_COLUMNS = [
    'kinase', 'substrate_epsd', 'position', 'probability', 'tissue',
    'kinase_gencode', 'substrate_gencode', 'correlation', 'p_value',
    'p_value_adj', 'significant', 'n_samples'
]


def load_extension_pairs():
    edges = pd.read_csv(EDGES_FILE, dtype=str)
    edges = edges[~edges['kinase'].str.startswith('FAMILY_')]
    pairs = edges[['kinase', 'substrate_epsd', 'position', 'core_probability']].drop_duplicates(
        subset=['kinase', 'substrate_epsd', 'position'])
    pairs['position'] = pairs['position'].astype(int)

    covered = set()
    for path in OLD_RESULTS:
        if os.path.exists(path):
            old = pd.read_csv(path, usecols=['kinase', 'substrate_epsd', 'position'], dtype=str)
            covered |= set(zip(old['kinase'], old['substrate_epsd'], old['position']))
    keys = list(zip(pairs['kinase'], pairs['substrate_epsd'], pairs['position'].astype(str)))
    logging.info("扩展边中的对: %d，旧结果已覆盖: %d", len(pairs),
                 sum(k in covered for k in keys))
    pairs = pairs[[k not in covered for k in keys]]
    logging.info("  待补充: %d 对", len(pairs))
    return pairs


def load_maps():
    kinase_map = pd.read_csv(os.path.join(DATA_DIR, 'kinase_gencode_mapping.csv'), dtype=str)
    substrate_map = pd.read_csv(
        os.path.join(DATA_DIR, 'substrate_gencode_mapping.csv'), dtype=str, keep_default_na=False)
    return (dict(zip(kinase_map['kinase'], kinase_map['gencode_id'])),
            dict(zip(substrate_map['epsd_id'], substrate_map['ensg_id'])))


def load_matrix(path, genes):
    header = pd.read_csv(path, nrows=0).columns.tolist()
    keep = [c for c in header if c == header[0] or c.split('.')[0] in genes]
    df = pd.read_csv(path, usecols=keep, dtype={header[0]: str}).set_index(header[0])
    df.columns = [c.split('.')[0] for c in df.columns]
    tissues = pd.Series(df.index, index=df.index).str.split('_', n=1).str[-1]
    logging.info("  %s: %d 样本 / %d 基因 / %d 组织", os.path.basename(path),
                 len(df), df.shape[1], tissues.nunique())
    return df, tissues


def correlate(matrix, tissue, pairs):
    records = []
    for row in pairs.itertuples(index=False):
        kin_gc, sub_gc = row.kinase_gencode, row.substrate_gencode
        values = matrix[[kin_gc, sub_gc]].dropna()
        if len(values) < 10 or values[kin_gc].nunique() < 2 or values[sub_gc].nunique() < 2:
            continue
        r, p = stats.pearsonr(values[kin_gc], values[sub_gc])
        if not np.isfinite(r) or not np.isfinite(p):
            continue
        records.append({
            'kinase': row.kinase, 'substrate_epsd': row.substrate_epsd,
            'position': row.position, 'probability': row.core_probability, 'tissue': tissue,
            'kinase_gencode': kin_gc, 'substrate_gencode': sub_gc,
            'correlation': r, 'p_value': p, 'n_samples': int(len(values)),
        })
    logging.info("  %s: %d 个有效结果", tissue, len(records))
    return records


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, f'gtex_ext_{datetime.now():%Y%m%d_%H%M%S}.log')
    handler = logging.FileHandler(log_path, encoding='utf-8')
    handler.setFormatter(logging.Formatter(
        '%(asctime)s [%(levelname)s] %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
    logging.getLogger().addHandler(handler)
    logging.getLogger().setLevel(logging.INFO)
    logging.info("日志文件: %s", log_path)

    kinase_map, substrate_map = load_maps()
    pairs = load_extension_pairs()
    pairs['kinase_gencode'] = pairs['kinase'].map(kinase_map).fillna('').str.split('.').str[0]
    pairs['substrate_gencode'] = pairs['substrate_epsd'].map(substrate_map).fillna('').str.split('.').str[0]
    pairs = pairs[(pairs['kinase_gencode'] != '') & (pairs['substrate_gencode'] != '')]
    pairs = pairs[pairs['kinase_gencode'] != pairs['substrate_gencode']]
    logging.info("  映射齐全: %d 对（激酶 %d / 底物 %d 个基因）", len(pairs),
                 pairs['kinase_gencode'].nunique(), pairs['substrate_gencode'].nunique())
    if pairs.empty:
        sys.exit("错误: 没有可计算的对")

    genes = set(pairs['kinase_gencode']) | set(pairs['substrate_gencode'])
    records = []
    for path in MATRICES:
        if not os.path.exists(path):
            logging.warning("表达矩阵缺失: %s", path)
            continue
        matrix, tissues = load_matrix(path, genes)
        for tissue, block in matrix.groupby(tissues.values, sort=True):
            sub_pairs = pairs[pairs['kinase_gencode'].isin(block.columns)
                              & pairs['substrate_gencode'].isin(block.columns)]
            if sub_pairs.empty:
                logging.info("  %s: 0 个有效结果", tissue)
                continue
            records.extend(correlate(block, tissue, sub_pairs))

    if not records:
        sys.exit("错误: 没有成功计算任何相关性")
    results = pd.DataFrame(records)
    results['p_value_adj'] = np.nan
    results['significant'] = False
    for _, indices in results.groupby('tissue').groups.items():
        reject, p_adj, _, _ = multipletests(results.loc[indices, 'p_value'], method='fdr_bh')
        results.loc[indices, 'p_value_adj'] = p_adj
        results.loc[indices, 'significant'] = reject
    results[OUTPUT_COLUMNS].to_csv(OUTPUT_FILE, index=False)
    logging.info("结果已保存: %s，%d 行 / %d 组织，显著 %d，覆盖对 %d",
                 OUTPUT_FILE, len(results), results['tissue'].nunique(),
                 int(results['significant'].sum()),
                 results.groupby(['kinase', 'substrate_epsd', 'position']).ngroups)


if __name__ == '__main__':
    main()
