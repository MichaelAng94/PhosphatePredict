import requests
import pandas as pd
from typing import List, Dict
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests
import logging
import time
import os
import re
import json
import gzip
import sys
import mygene
from datetime import datetime

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from data_prep.kinase_names import KinaseNamer

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

def download_gtex_expression(gencode_ids: List[str], tissues: List[str] = None, dataset_id: str = "gtex_v8"):
    """
    通过GTEx Portal API下载指定基因在指定组织中的表达数据。
    """
    all_data = []
    if tissues is None:
        tissues = get_all_tissues()
    base_url = "https://gtexportal.org/api/v2/expression/geneExpression"
    
    for gencode_id in gencode_ids:
        logging.info(f"正在下载基因 {gencode_id} 的表达数据...")
        # API请求参数
        params = {
            "gencodeId": gencode_id,
            "datasetId": dataset_id,
            "format": "json",
            "page": 0,
            "itemsPerPage": 250
        }
        if tissues:
            # 如果指定了组织列表，可以遍历组织分别请求以控制数据量
            for tissue in tissues:
                params["tissueSiteDetailId"] = tissue
                try:
                    response = requests.get(base_url, params=params, timeout=30)
                    if response.status_code == 200:
                        data = response.json()
                        for item in data.get('geneExpression', []):
                            all_data.append({
                                'gene': gencode_id,
                                'tissue': tissue,
                                'sample_id': item['sampleId'],
                                'tpm': item['median'],
                                'expression_unit': 'median TPM'
                            })
                    else:
                        logging.warning("  基因 %s 组织 %s 失败: %d", gencode_id[:20], tissue, response.status_code)
                except Exception as e:
                    logging.warning("  请求失败: %s", str(e)[:80])
    return pd.DataFrame(all_data)

def get_all_tissues(tissue_json: str = os.path.join(PROJECT_ROOT, 'aging_analysis/gtex/data/gtex_tissue_list.json')):
    """从本地文件加载GTEx v8组织列表"""
    logging.info("从本地文件加载 GTEx 组织列表: %s", tissue_json)
    with open(tissue_json, 'r') as f:
        data = json.load(f)
    tissues = [t['tissueSiteDetailId'] for t in data['data']]
    logging.info("  加载 %d 个组织", len(tissues))
    return tissues

def map_gene_names_to_gencode(gene_names: List[str]) -> dict:
    """
    通过 MyGene.info 服务将基因名列表映射到 GENCODE ID。
    """
    mg = mygene.MyGeneInfo()
    res = mg.querymany(gene_names, scopes='symbol', fields='ensembl.gene', species='human', as_dataframe=False)
    
    gene_to_gencode = {}
    for hit in res:
        if 'query' in hit and hit.get('notfound') is None:
            ensembl = hit.get('ensembl', {})
            gene_id = None
            if isinstance(ensembl, dict):
                gene_id = ensembl.get('gene')
            elif isinstance(ensembl, list) and len(ensembl) > 0:
                gene_id = ensembl[0].get('gene')
            if gene_id:
                gene_to_gencode[hit['query']] = gene_id
    return gene_to_gencode


# 新增：激酶基因名 → UniProt ID → GENCODE ID

def kinase_names_to_gencode(gene_names: List[str]) -> Dict[str, str]:
    """
    激酶基因名 → UniProt ID → GENCODE ID
    两步映射，提高覆盖率
    """
    mg = mygene.MyGeneInfo()
    
    # Step 1: 基因名 → UniProt ID
    logging.info("  Step 1: 基因名 → UniProt ID ...")
    res1 = mg.querymany(
        gene_names,
        scopes='symbol',
        fields='uniprot.Swiss-Prot,uniprot.TrEMBL',
        species='human',
        as_dataframe=False
    )
    
    name_to_uniprot = {}
    uniprot_ids = []
    for hit in res1:
        if 'query' not in hit or hit.get('notfound'):
            continue
        uniprot = hit.get('uniprot', {})
        uid = None
        if isinstance(uniprot, dict):
            uid = uniprot.get('Swiss-Prot') or uniprot.get('TrEMBL')
        elif isinstance(uniprot, list) and len(uniprot) > 0:
            # 取第一个
            u0 = uniprot[0]
            if isinstance(u0, dict):
                uid = u0.get('Swiss-Prot') or u0.get('TrEMBL')
            else:
                uid = u0
        if uid:
            name_to_uniprot[hit['query']] = uid
            if uid not in uniprot_ids:
                uniprot_ids.append(uid)
    
    logging.info("  Step 1 完成: %d/%d 基因名→UniProt", len(name_to_uniprot), len(gene_names))
    
    # Step 2: UniProt ID → GENCODE ID
    logging.info("  Step 2: UniProt ID → GENCODE ID ...")
    res2 = mg.querymany(
        uniprot_ids,
        scopes='uniprot',
        fields='ensembl.gene',
        species='human',
        as_dataframe=False
    )
    
    uniprot_to_gencode = {}
    for hit in res2:
        if 'query' not in hit or hit.get('notfound'):
            continue
        ensembl = hit.get('ensembl', {})
        gid = None
        if isinstance(ensembl, dict):
            gid = ensembl.get('gene')
        elif isinstance(ensembl, list) and len(ensembl) > 0:
            gid = ensembl[0].get('gene')
        if gid and gid.startswith('ENSG'):
            uniprot_to_gencode[hit['query']] = gid
    
    logging.info("  Step 2 完成: %d/%d UniProt→GENCODE", len(uniprot_to_gencode), len(uniprot_ids))
    
    # 合并两步
    result = {}
    for name in gene_names:
        uid = name_to_uniprot.get(name)
        if uid:
            gid = uniprot_to_gencode.get(uid)
            if gid:
                result[name] = gid
    
    logging.info("  最终映射: %d/%d", len(result), len(gene_names))
    return result


# 新增：加载激酶列表

def load_kinase_list(filepath: str = os.path.join(PROJECT_ROOT, 'aging_analysis/model_kinase_list.txt')) -> List[str]:
    """加载激酶基因名列表，自动清洗格式"""
    logging.info("加载激酶列表: %s", filepath)
    with open(filepath, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    
    kinase_names = []
    for line in lines:
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if '个激酶' in line:
            continue
        # 去掉括号内容: "ABL1(Abl)" → "ABL1"
        line = re.sub(r'\(.*?\)', '', line).strip()
        if line:
            kinase_names.append(line)
    
    logging.info("  加载 %d 个激酶基因名", len(kinase_names))
    return kinase_names


# 新增：从映射表反向查找底物的 ENSP ID

def get_epsd_to_ensp_reverse(mapping_file: str = os.path.join(PROJECT_ROOT, 'origin_data/mapping_ensp_to_epsd.csv')) -> Dict[str, str]:
    """
    反向查找：EPSD_ID → ENSP_ID
    从 mapping_ensp_to_epsd.csv 建立 epsd_id → ensp_id 映射
    返回: {epsd_id: ensp_id}
    """
    logging.info("从映射表反向查找 ENSP ID: %s", mapping_file)
    df = pd.read_csv(mapping_file, dtype=str)
    
    df_valid = df.dropna(subset=['epsd_id'])
    df_valid = df_valid[df_valid['epsd_id'].str.strip() != '']
    
    mapping = {}
    for _, row in df_valid.iterrows():
        epsd_id = str(row['epsd_id']).strip()
        ensp_id = str(row['ensp_id']).strip()
        if epsd_id and ensp_id and ensp_id.startswith('ENSP'):
            mapping[epsd_id] = ensp_id
    
    logging.info("  EPSD_ID → ENSP_ID: %d 条", len(mapping))
    return mapping


# 新增：从 CoPheeKSA 文件解析 ENSG ID（带版本号）

def load_ensg_from_copheeksa(
    pos_file: str = os.path.join(PROJECT_ROOT, 'CoPheeKSA/positive_KSA.csv'),
    neg_file: str = os.path.join(PROJECT_ROOT, 'CoPheeKSA/negative_KSA.csv')
) -> Dict[str, str]:
    """
    从 CoPheeKSA 文件解析 ENSP → ENSG 映射（带完整版本号）
    sites 格式: ENSG_ID|ENSP_ID|Position|Sequence|Label
    返回: {ensp_id(无版本): ensg_id(带版本)}
    """
    logging.info("从 CoPheeKSA 解析 ENSG ID...")
    
    ensp_to_ensg = {}
    
    for fname in [pos_file, neg_file]:
        if not os.path.exists(fname):
            logging.warning("  文件不存在: %s", fname)
            continue
        df = pd.read_csv(fname)
        for _, row in df.iterrows():
            site = str(row['sites']).strip()
            parts = site.split('|')
            if len(parts) >= 2:
                ensg_raw = parts[0].strip()   # ENSG00000160791.13
                ensp_raw = parts[1].strip()   # ENSP00000292303.4
                
                # 去掉版本号: ENSP00000292303.4 → ENSP00000292303
                ensp_nover = ensp_raw.split('.')[0]
                
                if ensp_nover.startswith('ENSP') and ensg_raw.startswith('ENSG'):
                    ensp_to_ensg[ensp_nover] = ensg_raw
    
    logging.info("  CoPheeKSA ENSP→ENSG: %d 条", len(ensp_to_ensg))
    return ensp_to_ensg


# 新增：从所有预测结果构建激酶-底物对

def build_ks_pairs_from_predictions(
    predictions_file: str = os.path.join(PROJECT_ROOT, 'prediction/kinase_substrate_predictions.csv'),
    epsd_to_ensp: Dict = None,
    top_k: int = 100000
) -> List[Dict]:
    """从预测结果构建激酶-底物对。"""
    logging.info("从预测结果构建激酶-底物对: %s", predictions_file)
    df = pd.read_csv(predictions_file)
    required = {'kinase', 'site', 'probability'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"预测文件缺少列: {sorted(missing)}")

    df = df.sort_values('probability', ascending=False).head(top_k)
    namer = KinaseNamer.load()
    ks_pairs = []
    invalid_sites = 0
    for row in df.itertuples(index=False):
        m = re.fullmatch(r'(EP\d+)_([STY])(\d+)', str(row.site).strip())
        if not m:
            invalid_sites += 1
            continue
        epsd_id, _, position = m.groups()
        kinase = namer.canonical(row.kinase)
        if not kinase:
            continue
        ks_pairs.append({
            'kinase': kinase,
            'substrate_epsd': epsd_id,
            'substrate_ensp': epsd_to_ensp.get(epsd_id, '') if epsd_to_ensp else '',
            'position': int(position),
            'probability': float(row.probability),
        })

    logging.info("  构建 %d 个对，跳过无效位点 %d 行", len(ks_pairs), invalid_sites)
    return ks_pairs


# 新增：从本地 .bed.gz 文件读取 GTEx 表达数据
def load_local_gtex_expression(
    gencode_ids: List[str],
    data_dir: str = os.path.join(PROJECT_ROOT, 'origin_data/expression_matrices/GTEx_Analysis_v11_eQTL_expression_matrices'),
    output_dir: str = os.path.join(PROJECT_ROOT, 'aging_analysis/gtex/data'),
    max_tissues: int = 10,
    tissues: List[str] = None
):
    """
    从本地 GTEx v11 eQTL 表达矩阵文件读取数据
    
    参数:
        gencode_ids: 需要提取的基因 ID 列表（完整带版本号，如 ENSG00000310526.1）
        data_dir: 本地表达矩阵文件目录
        output_dir: 输出目录
        max_tissues: 最多读取的组织数量（避免内存过大）
    
    返回:
        expr_df: 原始表达数据 DataFrame
        expr_matrix: 表达矩阵 [samples x genes]
    """
    os.makedirs(output_dir, exist_ok=True)
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"GTEx 表达矩阵目录不存在: {data_dir}")

    logging.info("从本地文件读取 GTEx 表达数据")
    logging.info("  数据目录: %s", data_dir)
    logging.info("  目标基因数: %d", len(gencode_ids))
    logging.info("  目标基因样例: %s", gencode_ids[:5])
    
    # 清理并验证输入
    valid_gencode_ids = []
    for gid in gencode_ids:
        if gid and isinstance(gid, str) and gid.strip():
            valid_gencode_ids.append(gid.strip())
        else:
            logging.warning("  无效基因 ID 被忽略: %s", str(gid))
    
    gencode_ids = valid_gencode_ids
    
    # 构建基因 ID 匹配集合（支持带/不带版本号匹配）
    gencode_set = set(gencode_ids)
    gencode_nover_set = {gid.split('.')[0] for gid in gencode_ids}
    
    # 打印目标基因（去版本号）
    target_genes_nover = sorted(gencode_nover_set)
    logging.info("  目标基因（去版本号）: %s", target_genes_nover[:10])
    
    matched_genes = set()  # 记录匹配到的基因
    
    # 查找所有 .bed.gz 文件
    bed_files = sorted([f for f in os.listdir(data_dir) if f.endswith('.bed.gz') and not f.endswith('.tbi')])
    logging.info("  找到 %d 个组织表达文件", len(bed_files))

    if tissues:
        keep = {f'{t}.v11.normalized_expression.bed.gz' for t in tissues}
        bed_files = [f for f in bed_files if f in keep]
        logging.info("  按指定组织过滤后: %d 个", len(bed_files))

    if len(bed_files) > max_tissues:
        logging.info("  限制为前 %d 个组织", max_tissues)
        bed_files = bed_files[:max_tissues]
    
    all_expr_dfs = []
    gene_found_count = 0
    
    for bed_file in bed_files:
        tissue_name = bed_file.replace('.v11.normalized_expression.bed.gz', '')
        bed_path = os.path.join(data_dir, bed_file)
        
        logging.info("  读取 %s ...", tissue_name)
        
        try:
            # 读取 BED 文件（gzip 压缩）
            with gzip.open(bed_path, 'rt') as f:
                # 读取头部获取样本 ID
                header = f.readline().strip().split('\t')
                sample_ids = header[4:]  # 前4列是 chr, start, end, gene_id
                
                # 读取数据行
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) < 5:
                        continue
                    
                    gene_id = parts[3].strip()  # 第4列是 gene_id
                    
                    # 匹配基因 ID（支持带版本号或不带）
                    matched = False
                    gene_id_nover = gene_id.split('.')[0]
                    
                    if gene_id in gencode_set:
                        matched = True
                    elif gene_id_nover in gencode_nover_set:
                        matched = True
                    
                    if matched:
                        matched_genes.add(gene_id_nover)
                    
                    if not matched:
                        continue
                    
                    gene_found_count += 1
                    
                    # 提取表达值
                    expr_values = [float(x) if x != 'NA' and x != '' else np.nan for x in parts[4:]]
                    
                    # 构建 DataFrame
                    for j, sample_id in enumerate(sample_ids):
                        all_expr_dfs.append({
                            'gene': gene_id,
                            'tissue': tissue_name,
                            'sample_id': sample_id,
                            'tpm': expr_values[j] if j < len(expr_values) else np.nan,
                            'expression_unit': 'normalized'
                        })
        
        except Exception as e:
            logging.warning("    读取失败: %s", str(e)[:80])
            continue
    
    logging.info("  合计匹配到 %d 个基因", len(matched_genes))
    logging.info("  匹配到的基因: %s", sorted(matched_genes)[:10])
    
    if gene_found_count == 0:
        logging.warning("  没有匹配到任何目标基因!")
        logging.warning("  请检查基因 ID 格式是否一致")
        return None, None
    
    logging.info("  匹配到 %d 个基因-样本组合", gene_found_count)
    
    # 构建 DataFrame
    expr_df = pd.DataFrame(all_expr_dfs)
    
    # 保存原始数据
    raw_file = os.path.join(output_dir, 'gtex_expression_raw.csv')
    expr_df.to_csv(raw_file, index=False)
    logging.info("  原始数据已保存: %s (%d 行)", raw_file, len(expr_df))
    
    # 转换为表达矩阵 [samples x genes]
    # 同一样本在不同组织中是不同的，所以用 sample_id + tissue 作为行索引
    expr_df['sample_tissue'] = expr_df['sample_id'] + '_' + expr_df['tissue']
    expr_matrix = expr_df.pivot_table(
        index='sample_tissue',
        columns='gene',
        values='tpm',
        aggfunc='first'
    )
    
    matrix_file = os.path.join(output_dir, 'gtex_expression_matrix.csv')
    expr_matrix.to_csv(matrix_file)
    logging.info("  表达矩阵已保存: %s (%s)", matrix_file, str(expr_matrix.shape))
    
    # 统计
    unique_genes = expr_df['gene'].nunique()
    logging.info("  唯一基因数: %d / %d 目标基因", unique_genes, len(gencode_set))
    
    return expr_df, expr_matrix

def load_substrate_mapping(mapping_file=os.path.join(PROJECT_ROOT, 'aging_analysis/gtex/data/full_substrate_mapping.csv')):
    """从 full_substrate_mapping.csv 加载 EPSD→ENSP/ENSG 映射。"""
    df = pd.read_csv(mapping_file, dtype=str, keep_default_na=False)
    required = {'epsd_id', 'ensp', 'ensg'}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"底物映射文件缺少列: {sorted(missing)}")
    df = df.apply(lambda col: col.str.strip())
    duplicated = df['epsd_id'].duplicated(keep=False)
    if duplicated.any():
        conflicts = df.loc[duplicated, 'epsd_id'].unique().tolist()
        raise ValueError(f"底物映射存在重复 EPSD: {conflicts[:10]}")
    epsd_to_ensp = dict(zip(df['epsd_id'], df['ensp']))
    epsd_to_ensg = dict(zip(df['epsd_id'], df['ensg']))
    logging.info("  底物 ENSG 映射: %d/%d", sum(bool(v) for v in epsd_to_ensg.values()), len(epsd_to_ensg))
    return epsd_to_ensp, epsd_to_ensg

# 新增：计算相关性
def calculate_correlations(
    expr_df: pd.DataFrame,
    ks_pairs: List[Dict],
    kinase_gencode_map: Dict,
    substrate_gencode_map: Dict
) -> pd.DataFrame:
    """分组织计算激酶-底物表达相关性，并在各组织内进行 BH-FDR 校正。"""
    logging.info("计算表达相关性 (%d 个对)", len(ks_pairs))
    required = {'gene', 'tissue', 'sample_id', 'tpm'}
    missing = required - set(expr_df.columns)
    if missing:
        raise ValueError(f"表达数据缺少列: {sorted(missing)}")

    output_columns = [
        'kinase', 'substrate_epsd', 'position', 'probability', 'tissue',
        'kinase_gencode', 'substrate_gencode', 'correlation', 'p_value',
        'p_value_adj', 'significant', 'n_samples'
    ]
    pair_records = []
    skip_kinase = 0
    skip_substrate = 0
    skip_same_gene = 0
    for pair in ks_pairs:
        kin_gc = kinase_gencode_map.get(pair['kinase'], '')
        sub_gc = substrate_gencode_map.get(pair['substrate_epsd'], '')
        if not kin_gc:
            skip_kinase += 1
            continue
        if not sub_gc:
            skip_substrate += 1
            continue
        kin_gc = kin_gc.split('.')[0]
        sub_gc = sub_gc.split('.')[0]
        if kin_gc == sub_gc:
            skip_same_gene += 1
            continue
        pair_records.append({
            **pair,
            'kinase_gencode': kin_gc,
            'substrate_gencode': sub_gc,
        })

    logging.info("  跳过（激酶无映射）: %d", skip_kinase)
    logging.info("  跳过（底物无映射）: %d", skip_substrate)
    logging.info("  跳过（激酶与底物同基因）: %d", skip_same_gene)
    logging.info("  进入表达匹配: %d", len(pair_records))

    expr_df = expr_df.copy()
    expr_df['gene_nover'] = expr_df['gene'].astype(str).str.split('.').str[0]
    expr_df['tpm'] = pd.to_numeric(expr_df['tpm'], errors='coerce')
    results = []
    for tissue, tissue_df in expr_df.groupby('tissue', sort=True):
        matrix = tissue_df.pivot_table(
            index='sample_id', columns='gene_nover', values='tpm', aggfunc='first'
        )
        gene_full = tissue_df.drop_duplicates('gene_nover').set_index('gene_nover')['gene'].to_dict()
        tissue_results = 0
        for pair in pair_records:
            kin_gc = pair['kinase_gencode']
            sub_gc = pair['substrate_gencode']
            if kin_gc not in matrix.columns or sub_gc not in matrix.columns:
                continue
            values = matrix[[kin_gc, sub_gc]].dropna()
            if len(values) < 10 or values[kin_gc].nunique() < 2 or values[sub_gc].nunique() < 2:
                continue
            r, p = stats.pearsonr(values[kin_gc], values[sub_gc])
            if not np.isfinite(r) or not np.isfinite(p):
                continue
            results.append({
                'kinase': pair['kinase'],
                'substrate_epsd': pair['substrate_epsd'],
                'position': pair.get('position'),
                'probability': pair.get('probability'),
                'tissue': tissue,
                'kinase_gencode': gene_full.get(kin_gc, kin_gc),
                'substrate_gencode': gene_full.get(sub_gc, sub_gc),
                'correlation': r,
                'p_value': p,
                'n_samples': int(len(values)),
            })
            tissue_results += 1
        logging.info("  %s: %d 个有效结果", tissue, tissue_results)

    results_df = pd.DataFrame(results, columns=output_columns)
    if results_df.empty:
        return results_df

    results_df['p_value_adj'] = np.nan
    results_df['significant'] = False
    for _, indices in results_df.groupby('tissue').groups.items():
        reject, p_adj, _, _ = multipletests(results_df.loc[indices, 'p_value'], method='fdr_bh')
        results_df.loc[indices, 'p_value_adj'] = p_adj
        results_df.loc[indices, 'significant'] = reject
    logging.info("  显著结果 (各组织内 FDR<0.05): %d/%d", results_df['significant'].sum(), len(results_df))
    return results_df

def normalize_kinase_names(kinase_list: List[str]) -> List[str]:
    """使用项目统一的激酶别名表生成唯一规范名。"""
    namer = KinaseNamer.load()
    normalized = [namer.canonical(name) for name in kinase_list]
    return list(dict.fromkeys(name for name in normalized if name))

# 主执行 (无参数)
if __name__ == '__main__':
    print("GTEx 激酶-底物表达相关性分析 (v7 - 分组织)")

    OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'aging_analysis/gtex')
    DATA_DIR = os.path.join(OUTPUT_DIR, 'data')
    PREDICTIONS_FILE = os.path.join(PROJECT_ROOT, 'prediction/kinase_substrate_predictions.csv')
    TOP_K = 100000

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    LOG_DIR = os.path.join(OUTPUT_DIR, 'logs')
    os.makedirs(LOG_DIR, exist_ok=True)
    LOG_FILE = os.path.join(LOG_DIR, f"aging_step1_gtex_{datetime.now():%Y%m%d_%H%M%S}.log")
    file_handler = logging.FileHandler(LOG_FILE, encoding='utf-8')
    file_handler.setFormatter(logging.Formatter('%(asctime)s [%(levelname)s] %(message)s'))
    logging.getLogger().addHandler(file_handler)
    logging.info("本地日志: %s", LOG_FILE)

    print("\n[Step 1/5] 激酶映射: 规范基因名 → UniProt → GENCODE ID...")
    prediction_kinases = pd.read_csv(PREDICTIONS_FILE, usecols=['kinase'])['kinase'].dropna().unique().tolist()
    kinase_names = normalize_kinase_names(prediction_kinases)
    logging.info("  预测激酶规范化: %d → %d", len(prediction_kinases), len(kinase_names))
    kinase_gencode_map = kinase_names_to_gencode(kinase_names)
    logging.info("  映射成功: %d/%d", len(kinase_gencode_map), len(kinase_names))
    pd.DataFrame(list(kinase_gencode_map.items()), columns=['kinase', 'gencode_id']).to_csv(
        os.path.join(DATA_DIR, 'kinase_gencode_mapping.csv'), index=False
    )

    print("\n[Step 2/5] 底物映射: EPSD_ID → ENSG_ID...")
    epsd_to_ensp, substrate_gencode_map = load_substrate_mapping()
    substrate_rows = [
        {'epsd_id': epsd, 'ensp_id': ensp, 'ensg_id': substrate_gencode_map.get(epsd, '')}
        for epsd, ensp in epsd_to_ensp.items()
    ]
    pd.DataFrame(substrate_rows).to_csv(
        os.path.join(DATA_DIR, 'substrate_gencode_mapping.csv'), index=False
    )

    print("\n[Step 3/5] 构建激酶-底物对 (从所有预测结果)...")
    ks_pairs = build_ks_pairs_from_predictions(PREDICTIONS_FILE, epsd_to_ensp, top_k=TOP_K)
    if not ks_pairs:
        print("✗ 错误: 没有构建出任何对!")
        sys.exit(1)

    print("\n[Step 4/5] 从本地文件读取 GTEx 表达数据...")
    all_gencode_ids = set()
    for pair in ks_pairs:
        kg = kinase_gencode_map.get(pair['kinase'], '')
        sg = substrate_gencode_map.get(pair['substrate_epsd'], '')
        if kg:
            all_gencode_ids.add(kg)
        if sg:
            all_gencode_ids.add(sg)
    all_gencode_ids = sorted(all_gencode_ids)
    logging.info("  需要提取 %d 个基因", len(all_gencode_ids))

    expr_df, _ = load_local_gtex_expression(
        all_gencode_ids,
        data_dir=os.path.join(PROJECT_ROOT, 'origin_data/expression_matrices/GTEx_Analysis_v11_eQTL_expression_matrices'),
        output_dir=DATA_DIR,
        max_tissues=30
    )
    if expr_df is None:
        print("✗ 错误: 表达数据读取失败!")
        sys.exit(1)

    print("\n[Step 5/5] 分组织计算表达相关性...")
    correlation_results = calculate_correlations(
        expr_df, ks_pairs, kinase_gencode_map, substrate_gencode_map
    )
    if correlation_results.empty:
        print("✗ 错误: 没有成功计算任何相关性!")
        sys.exit(1)

    corr_file = os.path.join(OUTPUT_DIR, 'gtex_correlation_results.csv')
    correlation_results.to_csv(corr_file, index=False)
    logging.info("  结果已保存: %s", corr_file)
    logging.info("  形状: %s", correlation_results.shape)

    print("\n" + "="*60)
    print("✓ 分析完成!")
    print("="*60)
    print(f"  激酶-底物-组织结果: {len(correlation_results)}")
    print(f"  显著结果 (各组织内 FDR<0.05): {correlation_results['significant'].sum()}")
    print(f"  输出: {OUTPUT_DIR}")
