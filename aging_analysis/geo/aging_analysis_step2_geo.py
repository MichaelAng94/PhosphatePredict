#!/usr/bin/env python3
"""
aging_analysis_step2_geo.py - GEO 基因表达与年龄的 Spearman 相关分析。

数据集：
- GSE8479：骨骼肌，年龄主要来自 characteristics_ch1。
- GSE11882：大脑，年龄主要来自 title，保留脑区信息。
- GSE133815：肝脏，年龄来自 title，必要时回退到 characteristics_ch1。

用法：
  python aging_analysis/geo/aging_analysis_step2_geo.py --dataset all
  python aging_analysis/geo/aging_analysis_step2_geo.py --dataset gse8479
  python aging_analysis/geo/aging_analysis_step2_geo.py --list

结果写入 aging_analysis/geo/data/，日志写入 aging_analysis/geo/logs/。
"""

import argparse
from datetime import datetime
import logging
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

try:
    import GEOparse
except ImportError:
    GEOparse = None
try:
    import scipy
    from scipy.stats import spearmanr
except ImportError:
    scipy = None
    spearmanr = None

try:
    import statsmodels
    from statsmodels.stats.multitest import multipletests
except ImportError:
    statsmodels = None
    multipletests = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / 'aging_analysis/geo/data'
RESULT_DIR = DATA_DIR
LOG_DIR = PROJECT_ROOT / 'aging_analysis/geo/logs'

DATASETS = {
    'GSE8479': {
        'tissue': 'skeletal muscle',
        'age_from': 'characteristics',
        'level': 'both',
        'description': '骨骼肌 (65 samples, 18-84 years)',
    },
    'GSE11882': {
        'tissue': 'brain',
        'age_from': 'title',
        'level': 'gene',
        'brain_region': True,
        'description': '大脑 4 脑区 (173 samples, 20-99 years)',
    },
    'GSE133815': {
        'tissue': 'liver',
        'age_from': 'title_then_characteristics',
        'level': 'gene',
        'description': '肝脏 (22 samples, 21-86 years)',
    },
}

GENE_SPLIT_RE = re.compile(r'\s*(?:///|;|---)\s*')
FDR_WARNING_EMITTED = False


def configure_logging():
    """同时配置控制台和本地文件日志，返回日志文件路径。"""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f'geo_step2_{datetime.now():%Y%m%d_%H%M%S}.log'
    formatter = logging.Formatter(
        '%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
    )

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    for handler in list(root_logger.handlers):
        root_logger.removeHandler(handler)
        handler.close()

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    file_handler = logging.FileHandler(log_file, encoding='utf-8')
    file_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)
    return log_file


def parse_age_string(age_str):
    """从明确年龄字段或 ``91yrs`` 形式解析年龄，并限制在 0–120 岁。"""
    if age_str is None or pd.isna(age_str):
        return np.nan
    text = str(age_str).strip()
    if not text:
        return np.nan

    try:
        age = float(text)
        return age if 0 <= age <= 120 else np.nan
    except ValueError:
        pass

    # 只接受直接的 age 字段，避免将 age at diagnosis 等字段当作当前年龄。
    match = re.search(r'\bage\s*(?::|=|_|-)?\s*(\d{1,3})(?!\d)', text, re.IGNORECASE)
    if match is None:
        # 兼容 GSE11882 的 female_91yrs / male_85years 标题。
        match = re.search(r'(?<!\d)(\d{1,3})\s*(?:years?|yrs?)(?![a-z])', text, re.IGNORECASE)
    if match is None:
        return np.nan

    age = float(match.group(1))
    return age if 0 <= age <= 120 else np.nan


def get_metadata_list(gsm, key):
    """将 GEOparse 的标量或列表 metadata 统一为列表。"""
    if key not in gsm.metadata:
        return []
    value = gsm.metadata[key]
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def join_metadata(values):
    return '; '.join(str(value).strip() for value in values if pd.notna(value) and str(value).strip())


def extract_brain_region(characteristics):
    for value in characteristics:
        match = re.search(r'brain\s*region\s*[:=]\s*(.+)', str(value), re.IGNORECASE)
        if match:
            return match.group(1).strip()
    return ''


def build_age_info(gse, samples, cfg, gse_id):
    """解析全部样本年龄，同时保留原始元数据供复核。"""
    records = []
    for sample in samples:
        gsm = gse.gsms[sample]
        titles = get_metadata_list(gsm, 'title')
        characteristics = get_metadata_list(gsm, 'characteristics_ch1')

        age_from = cfg['age_from']
        if age_from == 'characteristics':
            age_sources = characteristics
        elif age_from == 'title':
            age_sources = titles
        elif age_from == 'title_then_characteristics':
            age_sources = list(titles) + list(characteristics)
        else:
            raise ValueError(f'未知年龄来源配置: {age_from}')

        age = np.nan
        for source in age_sources:
            age = parse_age_string(source)
            if pd.notna(age):
                break

        record = {
            'sample': sample,
            'age': age,
            'title': join_metadata(titles),
            'characteristics': join_metadata(characteristics),
        }
        if cfg.get('brain_region'):
            record['brain_region'] = extract_brain_region(characteristics)
        records.append(record)

    age_df = pd.DataFrame(records)
    valid = age_df['age'].notna()
    logging.info('  有效年龄样本: %d/%d', valid.sum(), len(age_df))
    if valid.any():
        logging.info('  年龄范围: %g-%g', age_df.loc[valid, 'age'].min(), age_df.loc[valid, 'age'].max())

    failed = age_df.loc[~valid]
    for record in failed.head(5).to_dict('records'):
        logging.warning(
            '  年龄未能解析: sample=%s, title=%s, characteristics=%s',
            record['sample'], record['title'], record['characteristics'],
        )
    if len(failed) > 5:
        logging.warning('  其余 %d 条未解析记录已保存在 %s_age_info.csv', len(failed) - 5, gse_id)
    return age_df


def build_probe_to_gene(gpl):
    """从 GPL 注释表构建探针到首个标准基因符号的映射。"""
    table = gpl.table
    normalized_columns = {
        re.sub(r'[^a-z0-9]', '', str(column).lower()): column
        for column in table.columns
    }
    probe_column = next(
        (normalized_columns[key] for key in ('id', 'idref', 'probeid') if key in normalized_columns),
        None,
    )
    gene_column = next(
        (normalized_columns[key] for key in ('genesymbol', 'genesymbols', 'gene') if key in normalized_columns),
        None,
    )
    if probe_column is None or gene_column is None:
        raise ValueError(f'GPL 注释缺少探针或基因符号列；实际列: {list(table.columns)}')

    logging.info('  GPL 探针列: %s；基因符号列: %s', probe_column, gene_column)
    probe_to_gene = {}
    missing_tokens = {'', 'na', 'n/a', 'nan', 'none', 'null', '---'}
    for row in table[[probe_column, gene_column]].itertuples(index=False, name=None):
        probe_id, symbols = row
        if pd.isna(probe_id) or pd.isna(symbols):
            continue
        gene = next((part.strip() for part in GENE_SPLIT_RE.split(str(symbols)) if part.strip()), '')
        if gene.lower() in missing_tokens:
            continue
        probe_to_gene[str(probe_id).strip()] = gene
    return probe_to_gene


def collapse_to_genes(expr_df, probe_to_gene):
    """按映射后的基因符号分组，对同基因多探针的表达取均值。"""
    genes = pd.Series(
        [probe_to_gene.get(str(probe).strip(), np.nan) for probe in expr_df.index],
        index=expr_df.index,
    )
    mapped = genes.notna()
    if not mapped.any():
        return pd.DataFrame(columns=expr_df.columns)
    gene_expr = expr_df.loc[mapped].copy()
    gene_expr.index = genes.loc[mapped].to_numpy()
    gene_expr.index.name = 'gene'
    return gene_expr.groupby(level=0, sort=True).mean()


def safe_spearmanr(x, y):
    """计算成对完整样本的 Spearman 相关，返回 r、p 和实际样本数。"""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 3 or np.unique(x[mask]).size < 2 or np.unique(y[mask]).size < 2:
        return np.nan, np.nan, n
    r, p = spearmanr(x[mask], y[mask])
    return float(r), float(p), n


def apply_fdr(result_df, label):
    """使用 Benjamini-Hochberg 校正；缺少 statsmodels 时绝不以原 p 值代替。"""
    global FDR_WARNING_EMITTED
    result_df = result_df.copy()
    result_df['spearman_fdr'] = np.nan
    result_df['significant'] = False
    if result_df.empty:
        return result_df

    pvals = result_df['spearman_p'].to_numpy(dtype=float)
    valid = np.isfinite(pvals)
    if multipletests is None:
        if not FDR_WARNING_EMITTED:
            logging.warning('statsmodels 未安装，spearman_fdr 置为 NaN，significant 全为 False')
            FDR_WARNING_EMITTED = True
    elif valid.any():
        corrected = np.full(len(result_df), np.nan)
        corrected[valid] = multipletests(pvals[valid], method='fdr_bh')[1]
        result_df['spearman_fdr'] = corrected
        result_df['significant'] = result_df['spearman_fdr'] < 0.05

    logging.info('  %s p<0.05: %d', label, int((result_df['spearman_p'] < 0.05).sum()))
    logging.info('  %s FDR<0.05: %d', label, int(result_df['significant'].sum()))
    return result_df


def calculate_correlations(expr_df, age_df, id_column, label):
    """对探针或基因表达矩阵逐行计算年龄相关性。"""
    ages = age_df.set_index('sample')['age']
    valid_samples = [sample for sample in expr_df.columns if sample in ages.index and pd.notna(ages[sample])]
    age_values = ages.loc[valid_samples].to_numpy(dtype=float)
    results = []

    for i, (feature_id, row) in enumerate(expr_df[valid_samples].iterrows()):
        r, p, n = safe_spearmanr(age_values, row.to_numpy(dtype=float))
        if np.isfinite(r) and np.isfinite(p):
            results.append({
                id_column: feature_id,
                'spearman_r': r,
                'spearman_p': p,
                'n_samples': n,
            })
        if (i + 1) % 5000 == 0:
            logging.info('  %s进度: %d/%d', label, i + 1, len(expr_df))

    columns = [id_column, 'spearman_r', 'spearman_p', 'n_samples']
    result_df = pd.DataFrame(results, columns=columns)
    result_df = apply_fdr(result_df, label)
    return result_df.sort_values('spearman_p', kind='mergesort').reset_index(drop=True)


def save_result(result_df, output_file, label):
    result_df.to_csv(output_file, index=False)
    logging.info('  %s结果已保存: %s', label, output_file)


def analyze_dataset(gse_id, cfg):
    logging.info('=' * 70)
    logging.info('%s: %s 衰老分析', gse_id, cfg['tissue'])
    logging.info('=' * 70)

    cache_exists = (DATA_DIR / gse_id).exists()
    logging.info('  %s %s...', '读取缓存' if cache_exists else '下载', gse_id)
    gse = GEOparse.get_GEO(gse_id, destdir=str(DATA_DIR), silence=True)
    gsm_df = gse.pivot_samples('VALUE')
    logging.info('  样本数: %d，探针数: %d', gsm_df.shape[1], gsm_df.shape[0])

    samples = list(gsm_df.columns)
    age_df = build_age_info(gse, samples, cfg, gse_id)
    age_file = RESULT_DIR / f'{gse_id}_age_info.csv'
    age_df.to_csv(age_file, index=False)
    logging.info('  年龄信息已保存: %s', age_file)

    n_valid = int(age_df['age'].notna().sum())
    if n_valid < 10:
        logging.warning('  有效样本太少，跳过相关分析')
        return None
    if n_valid < 30:
        logging.warning('  有效样本仅 %d，Spearman 功效较低，FDR 结果需谨慎解释', n_valid)

    if not gse.gpls:
        raise ValueError(f'{gse_id} 缺少 GPL 注释，无法生成基因级结果')
    gpl = next(iter(gse.gpls.values()))
    logging.info('  探针 → 基因映射...')
    probe_to_gene = build_probe_to_gene(gpl)
    logging.info('  GPL 中有基因符号的探针数: %d', len(probe_to_gene))
    mapped_probe_count = sum(str(probe).strip() in probe_to_gene for probe in gsm_df.index)
    logging.info('  表达矩阵中成功映射探针数: %d/%d', mapped_probe_count, len(gsm_df))

    if cfg['level'] == 'both':
        logging.info('  计算 GSE8479 探针级 Spearman 相关...')
        probe_result = calculate_correlations(gsm_df, age_df, 'probe_id', '探针级')
        save_result(
            probe_result,
            RESULT_DIR / f'{gse_id}_age_correlation_probe_level.csv',
            '探针级',
        )

    logging.info('  合并到基因级别（同基因多探针取均值）...')
    gene_expr = collapse_to_genes(gsm_df, probe_to_gene)
    logging.info('  基因数: %d', len(gene_expr))
    if gene_expr.empty:
        raise ValueError(f'{gse_id} 没有可映射到基因的表达探针')

    logging.info('  计算基因级 Spearman 相关...')
    gene_result = calculate_correlations(gene_expr, age_df, 'gene', '基因级')
    save_result(gene_result, RESULT_DIR / f'{gse_id}_age_correlation.csv', '基因级')
    return gene_result


def log_dependency_versions():
    logging.info(
        '依赖版本: Python=%s, pandas=%s, numpy=%s, scipy=%s, GEOparse=%s, statsmodels=%s',
        sys.version.split()[0], pd.__version__, np.__version__,
        scipy.__version__ if scipy is not None else '未安装',
        getattr(GEOparse, '__version__', '未知') if GEOparse is not None else '未安装',
        statsmodels.__version__ if statsmodels is not None else '未安装',
    )


def main():
    parser = argparse.ArgumentParser(description='GEO 衰老分析 Step2')
    parser.add_argument(
        '--dataset', type=str.lower, default='all',
        choices=['all'] + [gse_id.lower() for gse_id in DATASETS],
        help='数据集: all, gse8479, gse11882, gse133815',
    )
    parser.add_argument('--list', action='store_true', help='列出支持的数据集')
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    log_file = configure_logging()
    logging.info('本地日志: %s', log_file)
    logging.info('项目根目录: %s', PROJECT_ROOT)
    logging.info('运行参数: dataset=%s, list=%s', args.dataset, args.list)
    log_dependency_versions()

    if args.list:
        print('支持的数据集:')
        for gse_id, cfg in DATASETS.items():
            print(f"  - {gse_id}: {cfg['description']}")
        return

    missing_dependencies = [
        name for name, module in (('GEOparse', GEOparse), ('scipy', scipy))
        if module is None
    ]
    if missing_dependencies:
        logging.error('缺少必需依赖: %s；未执行 GEO 分析', ', '.join(missing_dependencies))
        raise SystemExit(1)

    logging.info('=' * 70)
    logging.info('GEO 衰老分析 Step2')
    logging.info('=' * 70)

    selected = list(DATASETS) if args.dataset == 'all' else [args.dataset.upper()]
    results = {}
    for gse_id in selected:
        try:
            results[gse_id] = analyze_dataset(gse_id, DATASETS[gse_id])
        except Exception:
            results[gse_id] = None
            logging.exception('%s 分析失败', gse_id)

    logging.info('=' * 70)
    logging.info('分析完成汇总:')
    logging.info('-' * 70)
    for gse_id in selected:
        result_df = results.get(gse_id)
        if result_df is None:
            logging.info('%s: 分析失败或有效样本不足', gse_id)
            continue
        logging.info(
            '%s: %d 个基因, p<0.05=%d, FDR<0.05=%d',
            gse_id, len(result_df),
            int((result_df['spearman_p'] < 0.05).sum()),
            int(result_df['significant'].sum()),
        )
    logging.info('=' * 70)
    logging.info('结果目录: %s', RESULT_DIR)
    logging.info('日志文件: %s', log_file)
    logging.info('完成')


if __name__ == '__main__':
    main()
