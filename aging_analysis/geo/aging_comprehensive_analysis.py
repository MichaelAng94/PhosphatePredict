#!/usr/bin/env python3
"""
aging_comprehensive_analysis.py - 衰老相关激酶-底物综合分析

包含：
1. 差异表达分析 (DEG)
2. 激酶-底物对相关性分析（共表达）
4. 协同调控分析
5. 跨数据集整合与评分
6. 可视化与报告

用法:
  python aging_comprehensive_analysis.py --step all
  python aging_comprehensive_analysis.py --step deg
  python aging_comprehensive_analysis.py --step correlation
  python aging_comprehensive_analysis.py --step coregulation
  python aging_comprehensive_analysis.py --step integration
  python aging_comprehensive_analysis.py --step visualization
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import logging
import re
import warnings
from scipy import stats
from statsmodels.stats.multitest import multipletests
import json
from pathlib import Path
import glob
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import seaborn as sns
import matplotlib
import os

warnings.filterwarnings('ignore')

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# ============================================================
# 路径配置
# ============================================================
PRED_FILE = Path('prediction/kinase_substrate_predictions.csv')
MAPPING_FILE = Path('mapping_epsd_to_gene.csv')
KINASE_LIST_FILE = Path('model_kinase_list.txt')
KINASE_MAPPING_FILE = Path('kinase_mapping_final.csv')

GEO_DATA_DIR = Path('geo_data')
AGING_GEO_DIR = Path('aging_analysis/geo')
GTEx_DIR = Path('aging_analysis/gtex')

RESULT_DIR = Path('aging_analysis/comprehensive_results')
FIGURE_DIR = Path('aging_analysis/comprehensive_result/figures')

# ============================================================
# 数据集配置 - 每个GEO数据集的元信息
# ============================================================
GEO_DATASETS = {
    'GSE113957': {
        'description': 'Human whole blood, age range 1-96 years (HGPS+normal)',
        'tissue': 'whole_blood',
        'age_col': 'title',          # 年龄从title解析
        'data_file': 'gene_level_expression.csv',  # 已处理好的基因级表达
        'has_processed': True,
        'min_samples': 20,
        'age_threshold': 40,         # <40 = young, >=40 = old
        'platform': 'RNA-seq',
    },
    'GSE11882': {
        'description': 'Human brain postcentral gyrus, age 20-91',
        'tissue': 'brain',
        'age_col': 'title',
        'data_file': None,           # 需要从SOFT解析
        'soft_file': 'GSE11882.txt',
        'has_processed': False,
        'min_samples': 20,
        'age_threshold': 60,
        'platform': 'Affymetrix',
    },
    'GSE8479': {
        'description': 'Human brain, multiple regions',
        'tissue': 'brain',
        'age_col': 'title',
        'data_file': None,
        'soft_file': 'GSE8479.txt',
        'has_processed': False,
        'min_samples': 20,
        'age_threshold': 50,
        'platform': 'Affymetrix',
    },
}

# ============================================================
# 工具函数
# ============================================================

def load_predictions(min_prob=0.7):
    """加载预测结果"""
    df = pd.read_csv(PRED_FILE)
    df = df[df['Probability'] >= min_prob].copy()
    # 提取EPSD ID（去掉_S/T/Y后缀）
    df['epsd_id'] = df['Substrate_site'].str.replace(r'_S\d+$|_T\d+$|_Y\d+$', '', regex=True)
    logging.info(f"Loaded {len(df)} predictions with prob >= {min_prob}")
    return df


def load_mapping():
    """加载EPSD到基因符号的映射"""
    df = pd.read_csv(MAPPING_FILE)
    logging.info(f"Loaded {len(df)} EPSD-to-gene mappings")
    return df


def load_kinase_aliases():
    """加载激酶别名映射"""
    mapping = {}
    try:
        df = pd.read_csv(KINASE_MAPPING_FILE)
        # 尝试建立别名→标准名映射
        for _, row in df.iterrows():
            std_name = row.get('standard_name', row.get('gene_symbol', ''))
            if std_name:
                mapping[str(std_name).upper()] = std_name
    except Exception:
        pass

    # 补充从kinase_list读取
    try:
        with open(KINASE_LIST_FILE, 'r') as f:
            for line in f:
                name = line.strip()
                if name and name.upper() not in mapping:
                    mapping[name.upper()] = name
    except Exception:
        pass

    logging.info(f"Loaded {len(mapping)} kinase aliases")
    return mapping


def parse_age_from_title(title):
    """从样本标题解析年龄"""
    if pd.isna(title):
        return np.nan
    title = str(title).strip()
    # 匹配 Age_71, Age_86 等（GSE133815）
    m = re.search(r'age[\s_]*(\d+)', title, re.IGNORECASE)
    if m:
        return float(m.group(1))
    numbers = re.findall(r'(\d+)\s*(?:yr|yrs|year|years|yo|y|age|岁)', title, re.IGNORECASE)
    if numbers:
        return float(numbers[0])
    # 尝试直接找数字（如 "91yrs" 或 "91_yrs"）
    numbers = re.findall(r'(\d+)\s*(?:yr|yrs|year|years|yo|y)', title, re.IGNORECASE)
    if numbers:
        return float(numbers[0])
    # 更宽松: 找数字
    numbers = re.findall(r'(\d+)', title)
    if numbers:
        # 避免误匹配样本编号（通常年龄>0且<120）
        for n in numbers:
            val = float(n)
            if 1 <= val <= 120:
                return val
    return np.nan


def parse_age_from_characteristics(characteristics_list):
    """从 characteristics 列表解析年龄（GSE8479等数据集标题无年龄信息）"""
    for char in characteristics_list:
        char_lower = char.lower().strip()
        # 匹配 "age (yrs): 91", "age: 19", "age: 71" 等
        m = re.match(r'age\s*(?:\(?\s*yr?s?\s*\)?)?\s*[:=]\s*(\d+)', char_lower)
        if m:
            return float(m.group(1))
    return np.nan


def parse_sex_from_title(title, characteristics_list=None):
    """从样本标题或characteristics解析性别"""
    # 先从characteristics解析
    if characteristics_list:
        for char in characteristics_list:
            char_lower = char.lower().strip()
            if 'gender' in char_lower:
                if 'female' in char_lower:
                    return 'female'
                elif 'male' in char_lower and 'female' not in char_lower:
                    return 'male'
    # 回退到title
    if pd.isna(title):
        return 'unknown'
    title = str(title).lower()
    if 'female' in title or 'f_' in title or '_f' in title:
        return 'female'
    elif 'male' in title or 'm_' in title or '_m' in title:
        return 'male'
    return 'unknown'


def parse_geo_soft(filepath):
    """解析GEO SOFT格式文件，提取样本表达矩阵和元数据"""
    samples = {}
    current_gsm = None
    current_data = []
    in_data_table = False
    platform_map = {}  # probe_id -> gene_symbol

    logging.info(f"Parsing GEO SOFT file: {filepath}")

    platform_header = None
    gene_col_idx = None

    with open(filepath, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            line = line.rstrip('\n')

            # 解析平台信息（探针→基因映射）
            if line.startswith('^PLATFORM'):
                in_data_table = False
                continue

            if line.startswith('!platform_table_begin'):
                in_data_table = True
                platform_header = None
                continue
            if line.startswith('!platform_table_end'):
                in_data_table = False
                continue

            if in_data_table:
                if line.startswith('#') or line.startswith('!'):
                    continue
                parts = line.split('\t')
                if platform_header is None:
                    # 解析表头找 Gene Symbol 列
                    platform_header = parts
                    for idx, h in enumerate(parts):
                        if 'gene symbol' in h.lower():
                            gene_col_idx = idx
                            break
                    continue  # 跳过表头行
                if gene_col_idx is not None and len(parts) > gene_col_idx:
                    probe_id = parts[0]
                    gene_sym = parts[gene_col_idx]
                    if gene_sym and gene_sym not in ('', '--', '---', 'NA'):
                        gene_sym = gene_sym.split('///')[0].strip().split(' ')[0]
                        if gene_sym and gene_sym not in ('', '--'):
                            platform_map[probe_id] = gene_sym
                continue

            # 解析样本
            if line.startswith('^SAMPLE'):
                if current_gsm and current_data:
                    samples[current_gsm]['data'] = current_data
                current_gsm = line.split('=')[1].strip()
                samples[current_gsm] = {'metadata': {}, 'data': []}
                current_data = []
                in_data_table = False
                continue

            if current_gsm:
                # 解析元数据
                if line.startswith('!Sample_') or line.startswith('!sample_'):
                    match = re.match(r'![Ss]ample_(\w+)\s*=\s*(.*)', line)
                    if match:
                        key, val = match.group(1), match.group(2).strip()
                        if key in samples[current_gsm]['metadata']:
                            existing = samples[current_gsm]['metadata'][key]
                            if isinstance(existing, list):
                                existing.append(val)
                            else:
                                samples[current_gsm]['metadata'][key] = [existing, val]
                        else:
                            samples[current_gsm]['metadata'][key] = val

                # 数据表（同时兼容 !data_table_begin 和 !sample_table_begin）
                if line.startswith('!data_table_begin') or line.startswith('!sample_table_begin'):
                    in_data_table = True
                    current_data_header_parsed = False
                    continue
                if line.startswith('!data_table_end') or line.startswith('!sample_table_end'):
                    in_data_table = False
                    continue

                if in_data_table:
                    if line.startswith('#') or line.startswith('!'):
                        continue
                    parts = line.split('\t')
                    if len(parts) < 2:
                        continue
                    # 解析表头确定VALUE列位置
                    if not current_data_header_parsed:
                        current_data_header_parsed = True
                        current_value_col = 1  # 默认第2列
                        for idx, col in enumerate(parts):
                            if col.strip().upper() == 'VALUE':
                                current_value_col = idx
                                break
                        continue  # 跳过表头行
                    current_data.append((parts, current_value_col))

    # 最后一个样本
    if current_gsm and current_data:
        samples[current_gsm]['data'] = current_data

    # 构建表达矩阵
    sample_expr = {}
    sample_meta = {}

    for gsm, info in samples.items():
        data = info.get('data', [])
        meta = info.get('metadata', {})

        title = meta.get('title', '')
        if isinstance(title, list):
            title = title[0]

        # 从characteristics解析年龄（优先级高于title，处理GSE8479等）
        chars = meta.get('characteristics_ch1', [])
        if isinstance(chars, str):
            chars = [chars]
        age = parse_age_from_characteristics(chars) if chars else np.nan
        if np.isnan(age):
            age = parse_age_from_title(title)
        sex = parse_sex_from_title(title, characteristics_list=chars if chars else None)

        if np.isnan(age):
            continue

        sample_meta[gsm] = {
            'title': title,
            'age': age,
            'sex': sex,
        }

        expr = {}
        for row_info in data:
            if isinstance(row_info, tuple):
                parts, value_col = row_info
            else:
                parts, value_col = row_info, 1
            if len(parts) < 2:
                continue
            probe_id = parts[0]
            try:
                value = float(parts[value_col])
            except (ValueError, IndexError):
                continue

            if platform_map:
                gene = platform_map.get(probe_id, None)
                if gene:
                    # 同一基因多探针取均值
                    if gene in expr:
                        expr[gene] = (expr[gene] + value) / 2
                    else:
                        expr[gene] = value
            else:
                expr[probe_id] = value

        sample_expr[gsm] = expr

    # 转为DataFrame
    if not sample_expr:
        logging.warning(f"No samples with age info found in {filepath}")
        return pd.DataFrame(), pd.DataFrame()

    expr_df = pd.DataFrame(sample_expr).T
    meta_df = pd.DataFrame(sample_meta).T

    logging.info(f"Parsed {len(expr_df)} samples, {len(expr_df.columns)} genes from {filepath}")
    return expr_df, meta_df

# ============================================================
# Step 2: 相关性分析（激酶-底物对）
# ============================================================

def run_correlation_analysis(expr_df, meta_df, pred_df, mapping_df, kinase_aliases,
                            dataset_name, age_threshold):
    """激酶-底物对的表达相关性分析（全样本、年轻组、老年组）"""
    logging.info(f"[Correlation] Running correlation analysis for {dataset_name}...")

    epsd_to_gene = dict(zip(mapping_df['epsd_id'], mapping_df['gene_symbol']))

    # 获取所有预测对的基因列表
    pred_genes = set()
    for _, pred in pred_df.iterrows():
        kinase = pred['Kinase']
        substrate_gene = epsd_to_gene.get(pred['epsd_id'], None)
        pred_genes.add(kinase)
        if substrate_gene:
            pred_genes.add(substrate_gene)

    # 找到表达矩阵中有的基因
    available_genes = set(expr_df.columns) & pred_genes
    logging.info(f"[Correlation] {dataset_name}: {len(available_genes)}/{len(pred_genes)} genes found")

    # 分组
    valid = meta_df.dropna(subset=['age'])
    young_samples = valid[valid['age'] < age_threshold].index
    old_samples = valid[valid['age'] >= age_threshold].index

    results = []
    for _, pred in pred_df.iterrows():
        kinase = pred['Kinase']
        substrate_gene = epsd_to_gene.get(pred['epsd_id'], None)

        if not substrate_gene:
            continue

        # 查找激酶列
        kinase_col = None
        for col in expr_df.columns:
            if col.upper() == kinase.upper() or col == kinase:
                kinase_col = col
                break

        substrate_col = substrate_gene if substrate_gene in expr_df.columns else None

        if kinase_col is None or substrate_col is None:
            continue

        row = {
            'kinase': kinase,
            'substrate_site': pred['Substrate_site'],
            'substrate_gene': substrate_gene,
            'probability': pred['Probability'],
        }

        # 全样本相关性
        all_kin = expr_df[kinase_col].dropna()
        all_sub = expr_df[substrate_col].dropna()
        common = all_kin.index.intersection(all_sub.index)

        if len(common) >= 5:
            r, p = stats.pearsonr(all_kin[common], all_sub[common])
            row['all_pearson_r'] = r
            row['all_pearson_p'] = p
            row['all_n'] = len(common)
        else:
            continue

        # 年轻组
        young_common = common.intersection(young_samples)
        if len(young_common) >= 5:
            r_y, p_y = stats.pearsonr(all_kin[young_common], all_sub[young_common])
            row['young_pearson_r'] = r_y
            row['young_pearson_p'] = p_y
            row['young_n'] = len(young_common)
        else:
            row['young_pearson_r'] = np.nan
            row['young_pearson_p'] = np.nan
            row['young_n'] = len(young_common)

        # 老年组
        old_common = common.intersection(old_samples)
        if len(old_common) >= 5:
            r_o, p_o = stats.pearsonr(all_kin[old_common], all_sub[old_common])
            row['old_pearson_r'] = r_o
            row['old_pearson_p'] = p_o
            row['old_n'] = len(old_common)
        else:
            row['old_pearson_r'] = np.nan
            row['old_pearson_p'] = np.nan
            row['old_n'] = len(old_common)

        if not np.isnan(row.get('old_pearson_r', np.nan)) and not np.isnan(row.get('young_pearson_r', np.nan)):
            row['corr_diff_old_vs_young'] = row['old_pearson_r'] - row['young_pearson_r']
        else:
            row['corr_diff_old_vs_young'] = np.nan

        row['dataset'] = dataset_name
        results.append(row)

    if not results:
        return pd.DataFrame()

    corr_df = pd.DataFrame(results)

    # FDR 校正（全样本）
    valid_p = corr_df['all_pearson_p'].dropna()
    if len(valid_p) > 0:
        _, corr_df.loc[valid_p.index, 'all_pearson_fdr'], _, _ = multipletests(
            valid_p.values, method='fdr_bh'
        )
        corr_df['all_significant'] = (corr_df['all_pearson_fdr'] < 0.05) & (corr_df['all_pearson_r'] > 0)

    logging.info(f"[Correlation] {dataset_name}: {len(corr_df)} pairs tested, "
                 f"{corr_df['all_significant'].sum() if 'all_significant' in corr_df else 0} significant")
    return corr_df

def load_expression_dataset(dataset_name):
    """加载指定GEO数据集的表达矩阵和元数据"""
    cfg = GEO_DATASETS[dataset_name]

    if cfg['has_processed']:
        data_file = AGING_GEO_DIR / 'data' / cfg['data_file']
        if data_file.exists():
            expr_df = pd.read_csv(data_file, index_col=0)
            # 从列名解析年龄和性别
            meta = []
            for col in expr_df.columns:
                age = parse_age_from_title(col)
                sex = parse_sex_from_title(col)
                meta.append({'sample_id': col, 'title': col, 'age': age, 'sex': sex})
            meta_df = pd.DataFrame(meta).set_index('sample_id')
            # 转置为 samples × genes
            expr_df = expr_df.T
            logging.info(f"Loaded processed {dataset_name}: {expr_df.shape}")
            return expr_df, meta_df

    # 从SOFT文件解析
    soft_file = GEO_DATA_DIR / cfg.get('soft_file', f'{dataset_name}.txt')
    if soft_file.exists():
        expr_df, meta_df = parse_geo_soft(str(soft_file))
        return expr_df, meta_df

    logging.warning(f"Could not load dataset {dataset_name}")
    return pd.DataFrame(), pd.DataFrame()


def load_geo_age_results(results_dir=AGING_GEO_DIR / 'results'):
    """
    加载已有的 *_age_correlation.csv 文件（基因-年龄相关性）
    返回: {dataset_name: corr_df}
    corr_df 必须包含列: gene, correlation, p_value, fdr, significant
    """
    results = {}
    pattern = str(results_dir / '*_age_correlation.csv')
    
    for f in glob.glob(pattern):
        fname = os.path.basename(f)
        ds_name = fname.replace('_age_correlation.csv', '')
        try:
            df = pd.read_csv(f)
            # 统一列名
            # 假设有 'gene' 列，如果没有则尝试 'probe_id'
            if 'gene' not in df.columns:
                if 'probe_id' in df.columns:
                    df.rename(columns={'probe_id': 'gene'}, inplace=True)
                else:
                    # 尝试第一列作为基因名
                    df.rename(columns={df.columns[0]: 'gene'}, inplace=True)
            # 统一相关系数列
            if 'spearman_r' in df.columns:
                df.rename(columns={'spearman_r': 'correlation'}, inplace=True)
            elif 'correlation' not in df.columns:
                # 如果都没有，尝试找名为 'rho' 或 'r' 的列
                for col in ['rho', 'r', 'pearson_r']:
                    if col in df.columns:
                        df.rename(columns={col: 'correlation'}, inplace=True)
                        break
            # 统一 p 值列
            if 'spearman_p' in df.columns:
                df.rename(columns={'spearman_p': 'p_value'}, inplace=True)
            elif 'p_value' not in df.columns:
                for col in ['p', 'pval']:
                    if col in df.columns:
                        df.rename(columns={col: 'p_value'}, inplace=True)
                        break
            # 统一 fdr 列
            if 'spearman_fdr' in df.columns:
                df.rename(columns={'spearman_fdr': 'fdr'}, inplace=True)
            elif 'fdr' not in df.columns and 'adj_p' in df.columns:
                df.rename(columns={'adj_p': 'fdr'}, inplace=True)
            # 确保 significant 列存在
            if 'significant' not in df.columns and 'fdr' in df.columns:
                df['significant'] = df['fdr'] < 0.05
            # 只保留需要的列
            keep_cols = ['gene', 'correlation', 'p_value', 'fdr', 'significant']
            for col in keep_cols:
                if col not in df.columns:
                    df[col] = np.nan
            df = df[keep_cols]
            results[ds_name] = df
            logging.info(f"[LoadResults] Loaded {ds_name}: {len(df)} genes, "
                        f"{df['significant'].sum()} significant")
        except Exception as e:
            logging.warning(f"[LoadResults] Failed to load {f}: {e}")
    return results


def build_platform_map(platform_file):
    """从平台文件构建 probe_id → gene_symbol 映射（简化版，仅用于GSE8479映射）"""
    platform_map = {}
    if not os.path.exists(platform_file):
        return platform_map
    in_table = False
    header = None
    gene_col = None
    with open(platform_file, 'r', encoding='utf-8', errors='replace') as f:
        for line in f:
            line = line.rstrip('\n')
            if line.startswith('!platform_table_begin'):
                in_table = True
                continue
            if line.startswith('!platform_table_end'):
                in_table = False
                continue
            if not in_table:
                continue
            parts = line.split('\t')
            if header is None:
                header = parts
                for idx, h in enumerate(header):
                    if 'gene symbol' in h.lower():
                        gene_col = idx
                        break
                continue
            if gene_col is not None and len(parts) > gene_col:
                probe = parts[0]
                gene = parts[gene_col]
                if gene and gene not in ('', '--', '---'):
                    gene = gene.split('///')[0].strip().split(' ')[0]
                    platform_map[probe] = gene
    return platform_map


# ============================================================
# Step 1: 差异表达分析
# ============================================================

def run_deg_analysis(expr_df, meta_df, age_threshold, dataset_name,
                     lfc_cutoff=0.5, pval_cutoff=0.05):
    """
    差异表达分析（年轻 vs 老年）
    对于标准化后的表达数据使用limma-like t-test;
    对于RNA-seq原始counts使用DESeq2-like方法（这里简化用t-test + voom近似）
    """
    logging.info(f"[DEG] Running DEG analysis for {dataset_name}...")

    # 分组
    valid = meta_df.dropna(subset=['age'])
    if len(valid) < 10:
        logging.warning(f"[DEG] {dataset_name}: only {len(valid)} samples with age info, skipping")
        return pd.DataFrame()

    young_samples = valid[valid['age'] < age_threshold].index
    old_samples = valid[valid['age'] >= age_threshold].index

    logging.info(f"[DEG] {dataset_name}: {len(young_samples)} young, {len(old_samples)} old")

    if len(young_samples) < 3 or len(old_samples) < 3:
        logging.warning(f"[DEG] {dataset_name}: insufficient samples per group, skipping")
        return pd.DataFrame()

    # 只保留两组中都有的基因
    common_genes = expr_df.columns

    results = []
    for gene in common_genes:
        try:
            young_expr = expr_df.loc[young_samples, gene].dropna()
            old_expr = expr_df.loc[old_samples, gene].dropna()
        except KeyError:
            continue

        if len(young_expr) < 3 or len(old_expr) < 3:
            continue

        # 检查方差是否为0
        if young_expr.var() == 0 or old_expr.var() == 0:
            continue

        # Welch's t-test
        t_stat, p_val = stats.ttest_ind(young_expr, old_expr, equal_var=False)
        mean_young = young_expr.mean()
        mean_old = old_expr.mean()
        log2fc = np.log2(mean_old / mean_young) if mean_young > 0 else np.nan

        results.append({
            'gene': gene,
            'mean_young': mean_young,
            'mean_old': mean_old,
            'log2FC': log2fc,
            't_stat': t_stat,
            'p_value': p_val,
        })

    if not results:
        return pd.DataFrame()

    deg_df = pd.DataFrame(results)

    # FDR校正
    _, deg_df['adj_p_value'], _, _ = multipletests(deg_df['p_value'], method='fdr_bh')
    deg_df['significant'] = (abs(deg_df['log2FC']) >= lfc_cutoff) & (deg_df['adj_p_value'] < pval_cutoff)
    deg_df['direction'] = deg_df['log2FC'].apply(lambda x: 'up' if x > 0 else 'down' if x < 0 else 'neutral')
    deg_df['dataset'] = dataset_name

    n_sig = deg_df['significant'].sum()
    logging.info(f"[DEG] {dataset_name}: {n_sig} significant DEGs (|log2FC|>={lfc_cutoff}, adj.P<{pval_cutoff})")

    return deg_df


def annotate_deg_with_predictions(deg_df, pred_df, mapping_df, kinase_aliases):
    """标记预测对中的激酶和底物是否为DEG"""
    # 构建基因→EPSD的反向映射
    epsd_to_gene = dict(zip(mapping_df['epsd_id'], mapping_df['gene_symbol']))
    gene_to_epsd = {}
    for epsd, gene in epsd_to_gene.items():
        if gene not in gene_to_epsd:
            gene_to_epsd[gene] = []
        gene_to_epsd[gene].append(epsd)

    # 标准化激酶名
    deg_genes = set(deg_df['gene'].values)

    # 为每个预测对检查
    results = []
    for _, pred in pred_df.iterrows():
        kinase = pred['Kinase']
        epsd_id = pred['epsd_id']
        substrate_gene = epsd_to_gene.get(epsd_id, None)

        # 检查激酶是否为DEG（考虑别名）
        kinase_deg = None
        for alias, std in kinase_aliases.items():
            if kinase.upper() == alias:
                if std in deg_genes:
                    kinase_deg = deg_df[deg_df['gene'] == std].iloc[0] if len(deg_df[deg_df['gene'] == std]) > 0 else None
                break

        if kinase_deg is None and kinase in deg_genes:
            kinase_deg = deg_df[deg_df['gene'] == kinase].iloc[0] if len(deg_df[deg_df['gene'] == kinase]) > 0 else None

        # 检查底物是否为DEG
        substrate_deg = None
        if substrate_gene and substrate_gene in deg_genes:
            substrate_deg = deg_df[deg_df['gene'] == substrate_gene].iloc[0]

        result = {
            'kinase': kinase,
            'substrate_site': pred['Substrate_site'],
            'substrate_gene': substrate_gene,
            'probability': pred['Probability'],
            'kinase_is_deg': kinase_deg is not None and kinase_deg['significant'],
            'substrate_is_deg': substrate_deg is not None and substrate_deg['significant'],
        }
        if kinase_deg is not None:
            result['kinase_log2FC'] = kinase_deg['log2FC']
            result['kinase_adj_p'] = kinase_deg['adj_p_value']
        if substrate_deg is not None:
            result['substrate_log2FC'] = substrate_deg['log2FC']
            result['substrate_adj_p'] = substrate_deg['adj_p_value']

        # 同向性
        if kinase_deg is not None and substrate_deg is not None:
            if kinase_deg['significant'] and substrate_deg['significant']:
                result['same_direction'] = (kinase_deg['log2FC'] * substrate_deg['log2FC']) > 0
            else:
                result['same_direction'] = None
        else:
            result['same_direction'] = None

        results.append(result)

    return pd.DataFrame(results)


# ============================================================
# Step 2: 相关性分析
# ============================================================

# ============================================================
# Step 4: 协同调控分析
# ============================================================

def run_coregulation_analysis(deg_annotated_df):
    """
    分析激酶-底物对的表达变化是否协同
    条件：两者都是DEG
    """
    logging.info("[CoRegulation] Running co-regulation analysis...")

    # 筛选两者都是DEG的对
    both_deg = deg_annotated_df[
        deg_annotated_df['kinase_is_deg'] & deg_annotated_df['substrate_is_deg']
    ].copy()

    if len(both_deg) < 5:
        logging.warning(f"[CoRegulation] Only {len(both_deg)} pairs with both kinase and substrate as DEG")
        return pd.DataFrame(), None

    # 计算log2FC之间的相关性
    kinase_lfc = both_deg['kinase_log2FC'].values
    substrate_lfc = both_deg['substrate_log2FC'].values

    r, p = stats.pearsonr(kinase_lfc, substrate_lfc)

    logging.info(f"[CoRegulation] log2FC correlation: r={r:.4f}, p={p:.4e}, n={len(both_deg)}")

    # 标记同向变化的对
    both_deg['co_regulated'] = both_deg['same_direction'] == True

    return both_deg, {'r': r, 'p': p, 'n_pairs': len(both_deg)}


# ============================================================
# Step 5: 跨数据集整合与评分
# ============================================================

def integrate_and_score(age_corr_dict, deg_annotated_all_df, gtex_corr_file=None):
    logging.info("[Integration] Integrating across datasets using continuous scoring...")
    
    def pair_key(row):
        return f"{row['kinase']}|{row.get('substrate_site', row.get('substrate_gene', ''))}"

    # 预计算预测对 key 列表
    pred_keys = deg_annotated_all_df.apply(pair_key, axis=1).tolist()

    # 构建 DEG 连续得分映射
    deg_continuous_map = {}
    for idx, row in deg_annotated_all_df.iterrows():
        key = pred_keys[idx]
        if row.get('kinase_is_deg') and row.get('substrate_is_deg'):
            kin_lfc = row.get('kinase_log2FC', 0.0)
            sub_lfc = row.get('substrate_log2FC', 0.0)
            deg_continuous_map[key] = kin_lfc * sub_lfc
        else:
            deg_continuous_map[key] = 0.0

    pair_scores = {}

    # 遍历每个数据集计算年龄相关性连续得分
    for ds_name, age_df in age_corr_dict.items():
        gene_to_corr = dict(zip(age_df['gene'], age_df['correlation']))
        gene_to_sig = dict(zip(age_df['gene'], age_df['significant']))

        for idx, pred in deg_annotated_all_df.iterrows():
            key = pred_keys[idx]
            if key not in pair_scores:
                pair_scores[key] = {
                    'kinase': pred['kinase'],
                    'substrate_site': pred['substrate_site'],
                    'substrate_gene': pred.get('substrate_gene', ''),
                    'probability': pred.get('probability', 0),
                }
            kin_corr = gene_to_corr.get(pred['kinase'], 0.0)
            sub_corr = gene_to_corr.get(pred.get('substrate_gene', ''), 0.0)
            kin_sig = gene_to_sig.get(pred['kinase'], False)
            sub_sig = gene_to_sig.get(pred.get('substrate_gene', ''), False)

            if kin_sig and sub_sig:
                continuous = kin_corr * sub_corr
            else:
                continuous = 0.0
            pair_scores[key][f'{ds_name}_cont'] = continuous

    # 计算总得分（年龄相关性得分 + DEG得分）
    score_results = []
    for key, info in pair_scores.items():
        age_score = sum(info.get(f'{ds}_cont', 0.0) for ds in age_corr_dict.keys())
        deg_score = deg_continuous_map.get(key, 0.0)
        total_score = age_score + deg_score   # 可调整权重，例如 age_score * 1.0 + deg_score * 0.5

        result = {
            **info,
            'age_continuous_score': age_score,
            'deg_continuous_score': deg_score,
            'total_score': total_score,
            'score_details': json.dumps({'age_score': age_score, 'deg_score': deg_score})
        }
        score_results.append(result)

    score_df = pd.DataFrame(score_results).sort_values('total_score', ascending=False)
    logging.info(f"[Integration] Scored {len(score_df)} pairs. Score range: {score_df['total_score'].min():.4f} ~ {score_df['total_score'].max():.4f}")
    return score_df

# ============================================================
# Step 6: 可视化
def generate_visualizations(score_df, corr_all_df, deg_all_df, deg_annotated_all_df,
                           coreg_df, expr_datasets, meta_datasets):
    """生成所有可视化"""
    logging.info("[Visualization] Generating visualizations...")

    try:
        matplotlib.use('Agg')

        # 尝试设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

    except ImportError:
        logging.error("matplotlib/seaborn not installed. Skipping visualizations.")
        return

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 6a: 热图 - Top预测对的相关系数矩阵 ----
    if corr_all_df is not None and len(corr_all_df) > 0:
        top_pairs = score_df.head(50) if score_df is not None and len(score_df) > 0 else None

        if top_pairs is not None:
            # 构建相关系数矩阵: 行=预测对, 列=数据集+年龄组
            heat_data = {}
            for _, row in top_pairs.iterrows():
                pair_label = f"{row['kinase']}-{row.get('substrate_gene', '')}"
                pair_corr = {}
                for ds in GEO_DATASETS:
                    if f'{ds}_pearson_r' in row and not np.isnan(row.get(f'{ds}_pearson_r', np.nan)):
                        pair_corr[f'{ds}_all'] = row[f'{ds}_pearson_r']
                    if f'{ds}_old_r' in row and not np.isnan(row.get(f'{ds}_old_r', np.nan)):
                        pair_corr[f'{ds}_old'] = row[f'{ds}_old_r']
                    if f'{ds}_young_r' in row and not np.isnan(row.get(f'{ds}_young_r', np.nan)):
                        pair_corr[f'{ds}_young'] = row[f'{ds}_young_r']
                if pair_corr:
                    heat_data[pair_label] = pair_corr

            if heat_data:
                heat_df = pd.DataFrame(heat_data).T
                fig, ax = plt.subplots(figsize=(16, max(8, len(heat_df) * 0.3)))
                sns.heatmap(heat_df, cmap='RdBu_r', center=0, annot=True, fmt='.2f',
                           linewidths=0.5, ax=ax, vmin=-1, vmax=1)
                ax.set_title('Top Prediction Pairs: Correlation Across Datasets & Age Groups')
                plt.tight_layout()
                plt.savefig(FIGURE_DIR / 'heatmap_correlation_matrix.png', dpi=500)
                plt.close()
                logging.info("[Visualization] Saved heatmap_correlation_matrix.png")

    # ---- 6b: 散点图 - 高评分对的表达散点图 ----
    if score_df is not None and len(score_df) > 0:
        top_for_scatter = score_df.head(5)

        for idx, (_, pair) in enumerate(top_for_scatter.iterrows()):
            kinase = pair['kinase']
            substrate_gene = pair.get('substrate_gene', '')

            if not substrate_gene:
                continue

            fig, axes = plt.subplots(1, len(expr_datasets), figsize=(5 * len(expr_datasets), 5))
            if len(expr_datasets) == 1:
                axes = [axes]

            for ax_idx, (ds_name, (expr_df, meta_df)) in enumerate(expr_datasets.items()):
                ax = axes[ax_idx]
                # 找基因
                kinase_col = None
                for col in expr_df.columns:
                    if col.upper() == kinase.upper():
                        kinase_col = col
                        break
                substrate_col = substrate_gene if substrate_gene in expr_df.columns else None

                if kinase_col is None or substrate_col is None:
                    ax.text(0.5, 0.5, f'{ds_name}\nGene not found', ha='center', va='center')
                    continue

                valid = meta_df.dropna(subset=['age'])
                common = valid.index.intersection(expr_df.index)

                x = expr_df.loc[common, substrate_col]
                y = expr_df.loc[common, kinase_col]
                ages = meta_df.loc[common, 'age']

                young = ages < GEO_DATASETS[ds_name]['age_threshold']

                ax.scatter(x[young], y[young], c='blue', alpha=0.6, label='Young', s=30)
                ax.scatter(x[~young], y[~young], c='red', alpha=0.6, label='Old', s=30)

                if len(x.dropna()) > 5 and len(y.dropna()) > 5:
                    common_valid = x.dropna().index.intersection(y.dropna().index)
                    if len(common_valid) > 5:
                        r, p = stats.pearsonr(x[common_valid], y[common_valid])
                        ax.set_title(f'{ds_name}\nr={r:.3f}, p={p:.3e}')

                ax.set_xlabel(f'Substrate: {substrate_gene}')
                ax.set_ylabel(f'Kinase: {kinase}')
                ax.legend()

            fig.suptitle(f'Expression Correlation: {kinase} → {substrate_gene} (Score: {pair["total_score"]})')
            plt.tight_layout()
            plt.savefig(FIGURE_DIR / f'scatter_pair_{idx+1}_{kinase}_{substrate_gene}.png', dpi=500)
            plt.close()

        logging.info(f"[Visualization] Saved {len(top_for_scatter)} scatter plots")

    # ---- 6c: 火山图 ----
    if deg_all_df is not None and len(deg_all_df) > 0:
        for ds_name in deg_all_df['dataset'].unique():
            ds_deg = deg_all_df[deg_all_df['dataset'] == ds_name]

            fig, ax = plt.subplots(figsize=(10, 8))

            # 所有基因
            nonsig = ds_deg[~ds_deg['significant']]
            sig_up = ds_deg[ds_deg['significant'] & (ds_deg['direction'] == 'up')]
            sig_down = ds_deg[ds_deg['significant'] & (ds_deg['direction'] == 'down')]

            ax.scatter(nonsig['log2FC'], -np.log10(nonsig['adj_p_value'].clip(lower=1e-300)),
                      c='gray', alpha=0.3, s=10, label='Not significant')
            ax.scatter(sig_up['log2FC'], -np.log10(sig_up['adj_p_value'].clip(lower=1e-300)),
                      c='red', alpha=0.6, s=20, label='Up in aging')
            ax.scatter(sig_down['log2FC'], -np.log10(sig_down['adj_p_value'].clip(lower=1e-300)),
                      c='blue', alpha=0.6, s=20, label='Down in aging')

            ax.axhline(-np.log10(0.05), linestyle='--', color='black', alpha=0.5)
            ax.axvline(0.5, linestyle='--', color='black', alpha=0.3)
            ax.axvline(-0.5, linestyle='--', color='black', alpha=0.3)

            ax.set_xlabel('log2 Fold Change (Old/Young)')
            ax.set_ylabel('-log10(adjusted p-value)')
            ax.set_title(f'Volcano Plot: {ds_name}\n({sig_up.shape[0]} up, {sig_down.shape[0]} down)')
            ax.legend()

            plt.tight_layout()
            plt.savefig(FIGURE_DIR / f'volcano_{ds_name}.png', dpi=500)
            plt.close()

        logging.info("[Visualization] Saved volcano plots")

    # ---- 6d: 网络图数据（输出Cytoscape格式） ----
    if score_df is not None and len(score_df) > 0:
        top_network = score_df[score_df['total_score'] >= 1].head(200)

        if len(top_network) > 0:
            # 节点表
            nodes = []
            seen = set()
            for _, row in top_network.iterrows():
                kinase = row['kinase']
                substrate = row.get('substrate_gene', '')
                if kinase not in seen:
                    nodes.append({
                        'id': kinase,
                        'type': 'kinase',
                        'label': kinase,
                    })
                    seen.add(kinase)
                if substrate and substrate not in seen:
                    nodes.append({
                        'id': substrate,
                        'type': 'substrate',
                        'label': substrate,
                    })
                    seen.add(substrate)

            # 边表
            edges = []
            for _, row in top_network.iterrows():
                edges.append({
                    'source': row['kinase'],
                    'target': row.get('substrate_gene', ''),
                    'probability': row.get('probability', 0),
                    'total_score': row['total_score'],
                })

            pd.DataFrame(nodes).to_csv(FIGURE_DIR / 'cytoscape_nodes.csv', index=False)
            pd.DataFrame(edges).to_csv(FIGURE_DIR / 'cytoscape_edges.csv', index=False)
            logging.info(f"[Visualization] Saved Cytoscape files: {len(nodes)} nodes, {len(edges)} edges")

    # ---- 额外: 协同调控散点图 ----
    if coreg_df is not None and len(coreg_df) > 0:
        fig, ax = plt.subplots(figsize=(8, 8))

        co_reg = coreg_df[coreg_df['same_direction'] == True]
        anti_reg = coreg_df[coreg_df['same_direction'] == False]

        ax.scatter(co_reg['kinase_log2FC'], co_reg['substrate_log2FC'],
                  c='red', alpha=0.6, label=f'Co-regulated ({len(co_reg)})')
        ax.scatter(anti_reg['kinase_log2FC'], anti_reg['substrate_log2FC'],
                  c='blue', alpha=0.6, label=f'Anti-regulated ({len(anti_reg)})')

        ax.axhline(0, color='gray', linestyle='--', alpha=0.5)
        ax.axvline(0, color='gray', linestyle='--', alpha=0.5)

        # 拟合线
        all_valid = coreg_df.dropna(subset=['kinase_log2FC', 'substrate_log2FC'])
        if len(all_valid) > 2:
            z = np.polyfit(all_valid['kinase_log2FC'], all_valid['substrate_log2FC'], 1)
            p = np.poly1d(z)
            x_line = np.linspace(all_valid['kinase_log2FC'].min(), all_valid['kinase_log2FC'].max(), 100)
            ax.plot(x_line, p(x_line), 'r--', alpha=0.8, label=f'y={z[0]:.2f}x+{z[1]:.2f}')

        ax.set_xlabel('Kinase log2FC (Old/Young)')
        ax.set_ylabel('Substrate log2FC (Old/Young)')
        ax.set_title('Co-regulation: Kinase vs Substrate log2FC\n(Both significant DEGs)')
        ax.legend()

        plt.tight_layout()
        plt.savefig(FIGURE_DIR / 'coregulation_scatter.png', dpi=500)
        plt.close()
        logging.info("[Visualization] Saved coregulation_scatter.png")

    logging.info("[Visualization] All visualizations complete.")


# ============================================================
# 主流程
# ============================================================

def main():
    # 硬编码参数（无命令行参数）
    min_prob = 0.5
    lfc_cutoff = 0.5
    pval_cutoff = 0.05

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    # 加载公共数据
    pred_df = load_predictions(min_prob=min_prob)
    mapping_df = load_mapping()
    kinase_aliases = load_kinase_aliases()

    # 为预测对添加基因符号
    epsd_to_gene = dict(zip(mapping_df['epsd_id'], mapping_df['gene_symbol']))
    pred_df['substrate_gene'] = pred_df['epsd_id'].map(epsd_to_gene)
    # 只保留有基因映射的对
    pred_with_gene = pred_df.dropna(subset=['substrate_gene']).copy()
    logging.info(f"Predictions with gene mapping: {len(pred_with_gene)}/{len(pred_df)}")

    # GTEx相关性结果
    gtex_corr_file = GTEx_DIR / 'gtex_correlation_results.csv'

    # 加载数据集（仅用于 DEG 分析）
    expr_datasets = {}
    meta_datasets = {}
    
    for ds_name in GEO_DATASETS:
        expr_df, meta_df = load_expression_dataset(ds_name)
        if len(expr_df) > 0 and len(meta_df) > 0:
            expr_datasets[ds_name] = (expr_df, meta_df)
            logging.info(f"Dataset {ds_name}: {expr_df.shape[0]} samples, {expr_df.shape[1]} genes")
        else:
            logging.warning(f"Could not load dataset {ds_name}, skipping")

    # ========================
    # Step 1: DEG
    # ========================
    deg_all_dfs = []
    deg_annotated_all_dfs = []

    for ds_name, (expr_df, meta_df) in expr_datasets.items():
        cfg = GEO_DATASETS[ds_name]

        # 检查样本量
        valid_samples = meta_df.dropna(subset=['age'])
        if len(valid_samples) < cfg['min_samples']:
            logging.warning(f"[DEG] {ds_name}: only {len(valid_samples)} samples, below threshold {cfg['min_samples']}")
            continue

        deg_df = run_deg_analysis(
            expr_df, meta_df,
            age_threshold=cfg['age_threshold'],
            dataset_name=ds_name,
            lfc_cutoff=lfc_cutoff,
            pval_cutoff=pval_cutoff
        )

        if len(deg_df) > 0:
            deg_all_dfs.append(deg_df)
            deg_df.to_csv(f'{RESULT_DIR}/deg_{ds_name}.csv', index=False)

            # 标注预测对
            deg_annot = annotate_deg_with_predictions(deg_df, pred_with_gene, mapping_df, kinase_aliases)
            deg_annot['dataset'] = ds_name
            deg_annotated_all_dfs.append(deg_annot)

    deg_all_df = pd.concat(deg_all_dfs, ignore_index=True) if deg_all_dfs else pd.DataFrame()
    deg_annotated_all_df = pd.concat(deg_annotated_all_dfs, ignore_index=True) if deg_annotated_all_dfs else pd.DataFrame()

    if len(deg_all_df) > 0:
        deg_all_df.to_csv(f'{RESULT_DIR}/deg_all_datasets.csv', index=False)
        logging.info(f"[DEG] Total DEGs across datasets: {len(deg_all_df)}")

    if len(deg_annotated_all_df) > 0:
        deg_annotated_all_df.to_csv(f'{RESULT_DIR}/deg_annotated_predictions.csv', index=False)

    # ========================
    # Step 2: 加载已有的 GEO 年龄相关性结果
    # ========================
    
    logging.info("[Correlation] Running kinase-substrate correlation analysis...")
    corr_all_dfs = []
    for ds_name, (expr_df, meta_df) in expr_datasets.items():
        cfg = GEO_DATASETS[ds_name]
        corr_df = run_correlation_analysis(
            expr_df, meta_df, pred_with_gene, mapping_df, kinase_aliases,
            dataset_name=ds_name, age_threshold=cfg['age_threshold']
        )
        if len(corr_df) > 0:
            corr_all_dfs.append(corr_df)
            corr_df.to_csv(f'{RESULT_DIR}/correlation_{ds_name}.csv', index=False)
    corr_all_df = pd.concat(corr_all_dfs, ignore_index=True) if corr_all_dfs else pd.DataFrame()
    
    if len(corr_all_df) > 0:
        corr_all_df.to_csv(f'{RESULT_DIR}/correlation_all_datasets.csv', index=False)
        logging.info(f"[Correlation] Total correlation results: {len(corr_all_df)}")
    else:
        logging.warning("[Correlation] No correlation results loaded!")
        corr_all_df = pd.DataFrame()

    # ========================
    # Step 4: Co-regulation
    # ========================
    coreg_df = None
    coreg_stats = None

    if len(deg_annotated_all_df) > 0:
        # 按数据集分析
        coreg_dfs = []
        for ds_name in deg_annotated_all_df['dataset'].unique():
            ds_annot = deg_annotated_all_df[deg_annotated_all_df['dataset'] == ds_name]
            ds_coreg, ds_stats = run_coregulation_analysis(ds_annot)
            if ds_coreg is not None and len(ds_coreg) > 0:
                ds_coreg['dataset'] = ds_name
                coreg_dfs.append(ds_coreg)
                logging.info(f"[CoRegulation] {ds_name}: r={ds_stats['r']:.4f}, p={ds_stats['p']:.4e}")

        if coreg_dfs:
            coreg_df = pd.concat(coreg_dfs, ignore_index=True)
            coreg_df.to_csv(f'{RESULT_DIR}/coregulation_analysis.csv', index=False)

    # ========================
    # Step 5: Integration & Scoring
    # ========================
    score_df = None
    age_corr_dict = load_geo_age_results()

    score_df = integrate_and_score(
        age_corr_dict, deg_annotated_all_df,
        gtex_corr_file=str(gtex_corr_file) if gtex_corr_file.exists() else None
    )

    if score_df is not None and len(score_df) > 0:
        score_df.to_csv(f'{RESULT_DIR}/integrated_scores.csv', index=False)

        # 输出高评分对的摘要
        high_score = score_df[score_df['total_score'] >= 1]
        if len(high_score) > 0:
            high_score.to_csv(f'{RESULT_DIR}/high_score_pairs.csv', index=False)
            logging.info(f"[Integration] {len(high_score)} pairs with score >= 1")

        logging.info(f"[Integration] Score distribution:\n{score_df['total_score'].value_counts().sort_index()}")

    # ========================
    # Step 6: Visualization
    # ========================
    generate_visualizations(
        score_df, corr_all_df, deg_all_df, deg_annotated_all_df,
        coreg_df, expr_datasets, meta_datasets
    )

    # ========================
    # 生成总结报告
    # ========================
    report_lines = [
        "# 衰老相关激酶-底物综合分析报告",
        "",
        "## 分析概要",
        f"- 预测对数量 (prob >= {min_prob}): {len(pred_df)}",
        f"- 有基因映射的预测对: {len(pred_with_gene)}",
        f"- 分析的GEO数据集: {', '.join(expr_datasets.keys())}",
        f"- DEG阈值: |log2FC| >= {lfc_cutoff}, adj.P < {pval_cutoff}",
        "",
    ]

    if len(deg_all_df) > 0:
        for ds in deg_all_df['dataset'].unique():
            ds_deg = deg_all_df[deg_all_df['dataset'] == ds]
            n_sig = ds_deg['significant'].sum()
            n_up = (ds_deg['significant'] & (ds_deg['direction'] == 'up')).sum()
            n_down = (ds_deg['significant'] & (ds_deg['direction'] == 'down')).sum()
            report_lines.extend([
                f"### {ds}",
                f"- 显著DEG: {n_sig} (上调: {n_up}, 下调: {n_down})",
                "",
            ])

    if len(corr_all_df) > 0:
        n_sig_corr = corr_all_df.get('all_significant', pd.Series(dtype=bool)).sum()
        report_lines.extend([
            f"## 相关性分析",
            f"- 测试的预测对总数: {len(corr_all_df)}",
            f"- 显著正相关的对: {n_sig_corr}",
            "",
        ])

    if score_df is not None and len(score_df) > 0:
        report_lines.extend([
            f"## 整合评分",
            f"- 评分的预测对数: {len(score_df)}",
            f"- 评分 >= 3 的高信心对: {len(score_df[score_df['total_score'] >= 3])}",
            f"- 评分 >= 2 的对: {len(score_df[score_df['total_score'] >= 2])}",
            f"- 评分分布: {score_df['total_score'].value_counts().sort_index().to_dict()}",
            "",
        ])

    report_lines.extend([
        "## 输出文件",
        f"- 结果目录: {RESULT_DIR}",
        f"- 图表目录: {FIGURE_DIR}",
        "",
        "### DEG结果",
        "- deg_all_datasets.csv: 所有数据集的DEG结果",
        "- deg_annotated_predictions.csv: 预测对的DEG标注",
        "",
        "### 相关性结果",
        "- correlation_all_datasets.csv: 所有数据集的相关性结果",
        "",
        "### 整合评分",
        "- integrated_scores.csv: 跨数据集整合评分",
        "- high_score_pairs.csv: 高评分对 (score >= 3)",
        "",
        "### 可视化",
        "- heatmap_correlation_matrix.png: Top对相关系数热图",
        "- volcano_*.png: 各数据集火山图",
        "- scatter_pair_*.png: 高评分对表达散点图",
        "- coregulation_scatter.png: 协同调控散点图",
        "- cytoscape_nodes.csv / cytoscape_edges.csv: Cytoscape网络文件",
    ])

    report_text = '\n'.join(report_lines)
    with open(f'{RESULT_DIR}/analysis_report.md', 'w', encoding='utf-8') as f:
        f.write(report_text)

    logging.info(f"Analysis complete! Results saved to {RESULT_DIR}")


if __name__ == '__main__':
    main()
