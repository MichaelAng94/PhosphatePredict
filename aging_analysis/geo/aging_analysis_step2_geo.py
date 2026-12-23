#!/usr/bin/env python3
"""
aging_analysis_step2_geo_fixed.py - GEO 衰老分析（完全修复版）

关键修复：
1. 正确访问 GEOparse metadata（返回的是列表！）
2. 年龄解析逻辑完全重写
3. 移除所有语法错误

数据集：
- GSE8479: 骨骼肌, 65 样本, age 在 characteristics_ch1
- GSE11882: 大脑, 173 样本, age 在 title (female_91yrs)
- GSE133815: 肝脏, 22 样本, age 在 title (Age_71_Male) 和 characteristics_ch1

用法:
  python aging_analysis_step2_geo_fixed.py --dataset all
  python aging_analysis_step2_geo_fixed.py --dataset gse8479
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import re
import sys

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

WORK_DIR = Path('/mnt/d/Kinase-Diffusion')
DATA_DIR = WORK_DIR / 'aging_analysis/geo/data'
RESULT_DIR = WORK_DIR / 'aging_analysis/geo/results'
DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)


def parse_age_string(age_str):
    """解析年龄字符串，返回 float 或 NaN"""
    if pd.isna(age_str) or str(age_str).strip() == '':
        return np.nan
    age_str = str(age_str).strip()
    try:
        return float(age_str)
    except ValueError:
        pass
    numbers = re.findall(r'\d+', age_str)
    if numbers:
        return float(numbers[0])
    return np.nan


def safe_spearmanr(x, y):
    """安全计算 Spearman 相关性"""
    try:
        from scipy.stats import spearmanr
        mask = ~(np.isnan(x) | np.isnan(y))
        if mask.sum() < 3:
            return np.nan, np.nan
        r, p = spearmanr(x[mask], y[mask])
        return r, p
    except Exception as e:
        return np.nan, np.nan


def fdrcorrection(pvals):
    """FDR 校正"""
    try:
        from statsmodels.stats.multitest import fdrcorrection as fdr_bh
        _, p_fdr = fdr_bh(pvals)
        return p_fdr
    except ImportError:
        logging.warning('  statsmodels 未安装，跳过 FDR 校正')
        return pvals


def get_metadata_list(gsm, key):
    """
    获取 GEOparse GSM 的 metadata 列表
    GEOparse 的 metadata 值是列表，如：
    gsm.metadata['characteristics_ch1'] = ["Age: 19", "Gender: Male"]
    """
    if key in gsm.metadata:
        val = gsm.metadata[key]
        if isinstance(val, list):
            return val
        else:
            return [val]
    return []


# ─────────────────────────────────────────────────────────
# GSE8479 - 骨骼肌
# ─────────────────────────────────────────────────────────

def analyze_gse8479():
    """
    GSE8479: 骨骼肌, 65 样本, 18-84 岁
    年龄位置: characteristics_ch1 = ["Age: 19", "Gender: Male", ...]
    """
    logging.info('=' * 70)
    logging.info('GSE8479: 骨骼肌衰老分析（完全修复版）')
    logging.info('=' * 70)

    import GEOparse
    gse_id = 'GSE8479'

    if not (DATA_DIR / gse_id).exists():
        logging.info(f'  下载 {gse_id}...')
        gse = GEOparse.get_GEO(gse_id, destdir=str(DATA_DIR))
    else:
        logging.info(f'  读取缓存 {gse_id}...')
        gse = GEOparse.get_GEO(gse_id, destdir=str(DATA_DIR))

    gsm_df = gse.pivot_samples('VALUE')
    logging.info(f'  样本数: {gsm_df.shape[1]}, 探针数: {gsm_df.shape[0]}')

    # 解析年龄
    ages = []
    valid_samples = []

    for gsm_name in gsm_df.columns:
        gsm = gse.gsms[gsm_name]
        age_val = np.nan

        # 从 characteristics_ch1 解析
        chars_list = get_metadata_list(gsm, 'characteristics_ch1')
        for c in chars_list:
            if 'age' in c.lower():
                age_val = parse_age_string(c)
                if not pd.isna(age_val):
                    break

        ages.append(age_val)
        valid_samples.append(gsm_name)

    age_series = pd.Series(ages, index=gsm_df.columns)
    n_valid = age_series.notna().sum()
    logging.info(f'  有效年龄样本: {n_valid}/{len(ages)}')
    logging.info(f'  年龄范围: {age_series.min():.0f}-{age_series.max():.0f}')

    if n_valid < 10:
        logging.warning('  有效样本太少，跳过')
        return None

    # 计算相关性
    logging.info('  计算 Spearman 相关性（探针级别）...')
    expr_matrix = gsm_df[valid_samples].T
    age_values = age_series[valid_samples].values

    results = []
    for i, probe_id in enumerate(expr_matrix.columns):
        expr = expr_matrix[probe_id].values
        r, p = safe_spearmanr(age_values, expr)
        if not np.isnan(r):
            results.append({
                'probe_id': probe_id,
                'spearman_r': r,
                'spearman_p': p,
                'n_samples': n_valid
            })
        if (i + 1) % 5000 == 0:
            logging.info(f'  进度: {i+1}/{len(expr_matrix.columns)}')

    result_df = pd.DataFrame(results)
    if len(result_df) > 0:
        pvals = result_df['spearman_p'].values
        p_fdr = fdrcorrection(pvals)
        result_df['spearman_fdr'] = p_fdr
        result_df['significant'] = result_df['spearman_fdr'] < 0.05
        logging.info(f'  显著探针（FDR<0.05）: {result_df["significant"].sum()}')

    output_file = RESULT_DIR / f'{gse_id}_age_correlation.csv'
    result_df = result_df.sort_values('spearman_p')
    result_df.to_csv(output_file, index=False)
    logging.info(f'  结果已保存: {output_file}')

    age_file = RESULT_DIR / f'{gse_id}_age_info.csv'
    age_df = pd.DataFrame({
        'sample': valid_samples,
        'age': age_series[valid_samples].values
    })
    age_df.to_csv(age_file, index=False)
    logging.info(f'  年龄信息已保存: {age_file}')

    return result_df


# ─────────────────────────────────────────────────────────
# GSE11882 - 大脑
# ─────────────────────────────────────────────────────────

def analyze_gse11882():
    """
    GSE11882: 大脑 4 脑区, 173 样本, 20-99 岁
    年龄位置: title = ["female_91yrs", "male_85yrs", ...]
    """
    logging.info('=' * 70)
    logging.info('GSE11882: 大脑衰老分析（完全修复版）')
    logging.info('=' * 70)

    import GEOparse
    gse_id = 'GSE11882'

    if not (DATA_DIR / gse_id).exists():
        logging.info(f'  下载 {gse_id}...')
        gse = GEOparse.get_GEO(gse_id, destdir=str(DATA_DIR))
    else:
        logging.info(f'  读取缓存 {gse_id}...')
        gse = GEOparse.get_GEO(gse_id, destdir=str(DATA_DIR))

    gpl = list(gse.gpls.values())[0]
    gsm_df = gse.pivot_samples('VALUE')
    logging.info(f'  样本数: {gsm_df.shape[1]}, 探针数: {gsm_df.shape[0]}')

    # 解析年龄
    ages = []
    valid_samples = []

    for gsm_name in gsm_df.columns:
        gsm = gse.gsms[gsm_name]
        age_val = np.nan

        # 从 title 解析: "female_91yrs"
        title_list = get_metadata_list(gsm, 'title')
        for title in title_list:
            match = re.search(r'(\d+)yrs?', title, re.IGNORECASE)
            if match:
                age_val = float(match.group(1))
                break

        ages.append(age_val)
        valid_samples.append(gsm_name)

    age_series = pd.Series(ages, index=gsm_df.columns)
    n_valid = age_series.notna().sum()
    logging.info(f'  有效年龄样本: {n_valid}/{len(ages)}')
    logging.info(f'  年龄范围: {age_series.min():.0f}-{age_series.max():.0f}')

    if n_valid < 10:
        logging.warning('  有效样本太少，跳过')
        return None

    # 探针 → 基因映射
    logging.info('  探针 → 基因映射...')
    gpl_df = gpl.table
    probe_to_gene = {}
    if 'ID' in gpl_df.columns and 'Gene Symbol' in gpl_df.columns:
        for _, row in gpl_df.iterrows():
            probe_id = row['ID']
            gene_sym = row['Gene Symbol']
            if pd.notna(gene_sym) and str(gene_sym).strip() != '':
                gene = str(gene_sym).split(';')[0].strip()
                if gene:
                    probe_to_gene[probe_id] = gene
    logging.info(f'  映射探针数: {len(probe_to_gene)}')

    # 合并到基因级别
    logging.info('  合并到基因级别...')
    expr_matrix = gsm_df[valid_samples]
    gene_expr = {}
    for probe_id in expr_matrix.index:
        if probe_id in probe_to_gene:
            gene = probe_to_gene[probe_id]
            if gene not in gene_expr:
                gene_expr[gene] = []
            gene_expr[gene].append(expr_matrix.loc[probe_id].values)

    gene_expr_df = pd.DataFrame({
        gene: np.mean(vals, axis=0)
        for gene, vals in gene_expr.items()
    }).T
    logging.info(f'  基因数: {gene_expr_df.shape[0]}')

    # 计算相关性
    logging.info('  计算 Spearman 相关性（基因级别）...')
    age_values = age_series[valid_samples].values

    results = []
    for i, gene in enumerate(gene_expr_df.index):
        expr = gene_expr_df.loc[gene].values
        r, p = safe_spearmanr(age_values, expr)
        if not np.isnan(r):
            results.append({
                'gene': gene,
                'spearman_r': r,
                'spearman_p': p,
                'n_samples': n_valid
            })
        if (i + 1) % 2000 == 0:
            logging.info(f'  进度: {i+1}/{len(gene_expr_df)}')

    result_df = pd.DataFrame(results)
    if len(result_df) > 0:
        pvals = result_df['spearman_p'].values
        p_fdr = fdrcorrection(pvals)
        result_df['spearman_fdr'] = p_fdr
        result_df['significant'] = result_df['spearman_fdr'] < 0.05
        logging.info(f'  显著基因（FDR<0.05）: {result_df["significant"].sum()}')

    output_file = RESULT_DIR / f'{gse_id}_age_correlation.csv'
    result_df = result_df.sort_values('spearman_p')
    result_df.to_csv(output_file, index=False)
    logging.info(f'  结果已保存: {output_file}')

    age_file = RESULT_DIR / f'{gse_id}_age_info.csv'
    age_df = pd.DataFrame({
        'sample': valid_samples,
        'age': age_series[valid_samples].values,
        'title': [get_metadata_list(gse.gsms[s], 'title')[0] for s in valid_samples]
    })
    age_df.to_csv(age_file, index=False)
    logging.info(f'  年龄信息已保存: {age_file}')

    return result_df


# ─────────────────────────────────────────────────────────
# GSE133815 - 肝脏
# ─────────────────────────────────────────────────────────

def analyze_gse133815():
    """
    GSE133815: 肝脏, 22 样本, 21-86 岁
    年龄位置: title = ["Age_71_Male", ...]
              characteristics_ch1 = ["age: 71", ...]
    """
    logging.info('=' * 70)
    logging.info('GSE133815: 肝脏衰老分析（完全修复版）')
    logging.info('=' * 70)

    import GEOparse
    gse_id = 'GSE133815'

    if not (DATA_DIR / gse_id).exists():
        logging.info(f'  下载 {gse_id}...')
        gse = GEOparse.get_GEO(gse_id, destdir=str(DATA_DIR))
    else:
        logging.info(f'  读取缓存 {gse_id}...')
        gse = GEOparse.get_GEO(gse_id, destdir=str(DATA_DIR))

    gpl = list(gse.gpls.values())[0]
    gsm_df = gse.pivot_samples('VALUE')
    logging.info(f'  样本数: {gsm_df.shape[1]}, 探针数: {gsm_df.shape[0]}')

    # 解析年龄
    ages = []
    valid_samples = []

    for gsm_name in gsm_df.columns:
        gsm = gse.gsms[gsm_name]
        age_val = np.nan

        # 方式1: 从 title 解析 "Age_71_Male"
        title_list = get_metadata_list(gsm, 'title')
        for title in title_list:
            match = re.search(r'Age_(\d+)', title, re.IGNORECASE)
            if match:
                age_val = float(match.group(1))
                break

        # 方式2: 从 characteristics_ch1 解析 "age: 71"
        if pd.isna(age_val):
            chars_list = get_metadata_list(gsm, 'characteristics_ch1')
            for c in chars_list:
                if 'age' in c.lower():
                    age_val = parse_age_string(c)
                    if not pd.isna(age_val):
                        break

        ages.append(age_val)
        valid_samples.append(gsm_name)

    age_series = pd.Series(ages, index=gsm_df.columns)
    n_valid = age_series.notna().sum()
    logging.info(f'  有效年龄样本: {n_valid}/{len(ages)}')
    logging.info(f'  年龄范围: {age_series.min():.0f}-{age_series.max():.0f}')

    if n_valid < 10:
        logging.warning('  有效样本太少，跳过')
        return None

    # 探针 → 基因映射
    logging.info('  探针 → 基因映射...')
    gpl_df = gpl.table
    probe_to_gene = {}
    if 'ID' in gpl_df.columns and 'Gene Symbol' in gpl_df.columns:
        for _, row in gpl_df.iterrows():
            probe_id = row['ID']
            gene_sym = row['Gene Symbol']
            if pd.notna(gene_sym) and str(gene_sym).strip() != '':
                gene = str(gene_sym).split(';')[0].strip()
                if gene:
                    probe_to_gene[probe_id] = gene
    logging.info(f'  映射探针数: {len(probe_to_gene)}')

    # 合并到基因级别
    logging.info('  合并到基因级别...')
    expr_matrix = gsm_df[valid_samples]
    gene_expr = {}
    for probe_id in expr_matrix.index:
        if probe_id in probe_to_gene:
            gene = probe_to_gene[probe_id]
            if gene not in gene_expr:
                gene_expr[gene] = []
            gene_expr[gene].append(expr_matrix.loc[probe_id].values)

    gene_expr_df = pd.DataFrame({
        gene: np.mean(vals, axis=0)
        for gene, vals in gene_expr.items()
    }).T
    logging.info(f'  基因数: {gene_expr_df.shape[0]}')

    # 计算相关性
    logging.info('  计算 Spearman 相关性（基因级别）...')
    age_values = age_series[valid_samples].values

    results = []
    for i, gene in enumerate(gene_expr_df.index):
        expr = gene_expr_df.loc[gene].values
        r, p = safe_spearmanr(age_values, expr)
        if not np.isnan(r):
            results.append({
                'gene': gene,
                'spearman_r': r,
                'spearman_p': p,
                'n_samples': n_valid
            })

    result_df = pd.DataFrame(results)
    if len(result_df) > 0:
        pvals = result_df['spearman_p'].values
        p_fdr = fdrcorrection(pvals)
        result_df['spearman_fdr'] = p_fdr
        result_df['significant'] = result_df['spearman_fdr'] < 0.05
        logging.info(f'  显著基因（FDR<0.05）: {result_df["significant"].sum()}')

    output_file = RESULT_DIR / f'{gse_id}_age_correlation.csv'
    result_df = result_df.sort_values('spearman_p')
    result_df.to_csv(output_file, index=False)
    logging.info(f'  结果已保存: {output_file}')

    return result_df


# ─────────────────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='GEO 衰老分析（完全修复版）')
    parser.add_argument('--dataset', type=str, default='all',
                        help='数据集: all, gse8479, gse11882, gse133815')
    parser.add_argument('--list', action='store_true', help='列出支持的数据集')
    args = parser.parse_args()

    if args.list:
        print('支持的数据集:')
        print('  - GSE8479: 骨骼肌 (65 samples, 18-84 years)')
        print('  - GSE11882: 大脑 4 脑区 (173 samples, 20-99 years)')
        print('  - GSE133815: 肝脏 (22 samples, 21-86 years)')
        return

    logging.info('=' * 70)
    logging.info('GEO 衰老分析 Step2（完全修复版）')
    logging.info('=' * 70)

    results = {}

    if args.dataset in ['all', 'gse8479']:
        try:
            results['GSE8479'] = analyze_gse8479()
        except Exception as e:
            logging.error(f'  GSE8479 分析失败: {e}')
            import traceback
            traceback.print_exc()

    if args.dataset in ['all', 'gse11882']:
        try:
            results['GSE11882'] = analyze_gse11882()
        except Exception as e:
            logging.error(f'  GSE11882 分析失败: {e}')
            import traceback
            traceback.print_exc()

    if args.dataset in ['all', 'gse133815']:
        try:
            results['GSE133815'] = analyze_gse133815()
        except Exception as e:
            logging.error(f'  GSE133815 分析失败: {e}')
            import traceback
            traceback.print_exc()

    logging.info('=' * 70)
    logging.info('分析完成汇总:')
    logging.info('-' * 70)
    for name, df in results.items():
        if df is not None:
            n_sig = df['significant'].sum() if 'significant' in df.columns else 0
            logging.info(f'{name}: {len(df)} 个条目, {n_sig} 个显著')
        else:
            logging.info(f'{name}: 分析失败')
    logging.info('=' * 70)
    logging.info(f'结果目录: {RESULT_DIR}')
    logging.info('完成！')


if __name__ == '__main__':
    main()
