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
import mygene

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

def get_all_tissues(tissue_json: str = 'gtex_tissue_list.json'):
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

def load_kinase_list(filepath: str = 'model_kinase_list.txt') -> List[str]:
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

def get_epsd_to_ensp_reverse(mapping_file: str = 'mapping_ensp_to_epsd.csv') -> Dict[str, str]:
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
    pos_file: str = 'CoPheeKSA/positive_KSA.csv',
    neg_file: str = 'CoPheeKSA/negative_KSA.csv'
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
    predictions_file: str = 'prediction/kinase_substrate_predictions.csv',
    epsd_to_ensp: Dict = None,
    top_k: int = 100000
) -> List[Dict]:
    """
    从所有预测结果构建激酶-底物对
    底物: Substrate_site → 提取 EPSD_ID → 反向查 mapping 得 ENSP_ID
    返回: [{'kinase': name, 'substrate_epsd': epsd_id, 'substrate_ensp': ensp_id}, ...]
    """
    logging.info("从预测结果构建激酶-底物对: %s", predictions_file)
    df = pd.read_csv(predictions_file)
    
    df_sorted = df.sort_values('Probability', ascending=False).head(top_k)
    
    ks_pairs = []
    for _, row in df_sorted.iterrows():
        kinase = str(row['Kinase']).strip()
        
        substrate_site = str(row['Substrate_site']).strip()
        m = re.match(r'(EP\d+)_', substrate_site)
        if not m:
            continue
        epsd_id = m.group(1)
        
        ensp_id = epsd_to_ensp.get(epsd_id, '') if epsd_to_ensp else ''
        
        if kinase and epsd_id:
            ks_pairs.append({
                'kinase': kinase,
                'substrate_epsd': epsd_id,
                'substrate_ensp': ensp_id,
            })
    
    logging.info("  构建 %d 个对", len(ks_pairs))
    return ks_pairs


# 新增：从本地 .bed.gz 文件读取 GTEx 表达数据
def load_local_gtex_expression(
    gencode_ids: List[str],
    data_dir: str = 'expression_matrices/GTEx_Analysis_v11_eQTL_expression_matrices',
    output_dir: str = 'aging_analysis/gtex/data',
    max_tissues: int = 10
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

def load_substrate_mapping(mapping_file='aging_analysis/gtex/data/full_substrate_mapping.csv'):
    """从 full_substrate_mapping.csv 加载底物映射"""
    df = pd.read_csv(mapping_file)
    # 构建 epsd -> ensp 映射
    epsd_to_ensp = dict(zip(df['epsd_id'], df['ensp']))
    # 构建 ensp -> ensg 映射（去重）
    ensp_to_ensg = dict(zip(df['ensp'], df['ensg']))
    return epsd_to_ensp, ensp_to_ensg

# 新增：计算相关性
def calculate_correlations(
    expr_matrix: pd.DataFrame,
    ks_pairs: List[Dict],
    kinase_gencode_map: Dict,
    substrate_gencode_map: Dict
) -> pd.DataFrame:
    """计算激酶-底物对表达相关性"""
    logging.info("计算表达相关性 (%d 个对)", len(ks_pairs))
    
    results = []
    genes_in_matrix = set(expr_matrix.columns)
    # 构建去版本号的列名映射
    gene_nover_to_full = {col.split('.')[0]: col for col in genes_in_matrix}
    
    logging.info("  表达矩阵基因数: %d", len(genes_in_matrix))
    logging.info("  表达矩阵基因样例: %s", list(genes_in_matrix)[:5])
    
    skip_kinase = 0
    skip_substrate = 0
    
    for i, pair in enumerate(ks_pairs):
        kinase = pair['kinase']
        substrate_epsd = pair['substrate_epsd']
        substrate_ensp = pair['substrate_ensp']
        
        # 激酶 GENCODE ID（可能是带或不带版本号）
        kin_gc = kinase_gencode_map.get(kinase, '')
        if not kin_gc:
            skip_kinase += 1
            continue
        
        # 尝试直接匹配，再尝试去版本号匹配
        kin_gc_in_matrix = None
        if kin_gc and isinstance(kin_gc, str) and kin_gc.strip():
            if kin_gc in genes_in_matrix:
                kin_gc_in_matrix = kin_gc
            else:
                kin_gc_nover = kin_gc.split('.')[0]
                if kin_gc_nover in gene_nover_to_full:
                    kin_gc_in_matrix = gene_nover_to_full[kin_gc_nover]
        
        if not kin_gc_in_matrix:
            skip_kinase += 1
            continue
        
        # 底物 GENCODE ID（可能是带或不带版本号）
        sub_gc = substrate_gencode_map.get(substrate_ensp, '')
        if not sub_gc:
            skip_substrate += 1
            continue
        
        # 尝试直接匹配，再尝试去版本号匹配
        sub_gc_in_matrix = None
        if sub_gc and isinstance(sub_gc, str) and sub_gc.strip():
            if sub_gc in genes_in_matrix:
                sub_gc_in_matrix = sub_gc
            else:
                sub_gc_nover = sub_gc.split('.')[0]
                if sub_gc_nover in gene_nover_to_full:
                    sub_gc_in_matrix = gene_nover_to_full[sub_gc_nover]
        
        if not sub_gc_in_matrix:
            skip_substrate += 1
            continue
        
        # 提取表达向量
        kin_expr = expr_matrix[kin_gc_in_matrix].values
        sub_expr = expr_matrix[sub_gc_in_matrix].values
        
        # 去除 NaN
        mask = ~(np.isnan(kin_expr) | np.isnan(sub_expr))
        if mask.sum() < 10:
            continue
        
        r, p = stats.pearsonr(kin_expr[mask], sub_expr[mask])
        
        results.append({
            'kinase': kinase,
            'substrate_epsd': substrate_epsd,
            'kinase_gencode': kin_gc_in_matrix,
            'substrate_gencode': sub_gc_in_matrix,
            'correlation': r,
            'p_value': p,
            'n_samples': int(mask.sum()),
        })
        
        if (i + 1) % 50 == 0:
            logging.info("  进度: %d/%d", i + 1, len(ks_pairs))
    
    logging.info("  跳过（激酶无匹配）: %d", skip_kinase)
    logging.info("  跳过（底物无匹配）: %d", skip_substrate)
    
    results_df = pd.DataFrame(results)
    
    if len(results_df) > 0:
        reject, p_adj, _, _ = multipletests(results_df['p_value'].values, method='fdr_bh')
        results_df['p_value_adj'] = p_adj
        results_df['significant'] = reject
        logging.info("  显著对 (FDR<0.05): %d/%d", reject.sum(), len(reject))
    
    return results_df

def normalize_kinase_names(kinase_list: List[str]) -> List[str]:
    """手动标准化激酶名称，将非标准名映射到官方基因符号"""
    name_map = {
        'A-Raf': 'ARAF', 'ABL': 'ABL1', 'ACK': 'TNK2', 'ALK1': 'ACVRL1',
        'ALK4': 'ACVR1B', 'AMPKA1': 'PRKAA1', 'AMPKA2': 'PRKAA2','AMPKa1': 'PRKAA1', 'AMPKa2': 'PRKAA2',
        'AMPKB1': 'PRKAB1', 'AMPKG2': 'PRKAG2', 'AMPK_group': 'PRKAA1',
        'AMPKa': 'PRKAA1', 'AXL': 'AXL', 'BARK1': 'GRK2', 'BARK2': 'GRK3',
        'BTK': 'BTK', 'CaMKII': 'CAMK2A', 'CaMKIV': 'CAMK4', 'CDK1': 'CDK1',
        'CDK2': 'CDK2', 'CDK4': 'CDK4', 'CDK5': 'CDK5', 'CDK6': 'CDK6',
        'CDK7': 'CDK7', 'CDK9': 'CDK9', 'CHK1': 'CHEK1', 'CHK2': 'CHEK2',
        'CK1': 'CSNK1A1', 'CK2': 'CSNK2A1', 'CLK1': 'CLK1', 'CLK2': 'CLK2',
        'CSK': 'CSK', 'COT': 'MAP3K8', 'CRAF': 'RAF1', 'DYRK1A': 'DYRK1A',
        'DYRK2': 'DYRK2', 'EGFR': 'EGFR', 'ERK1': 'MAPK3', 'ERK2': 'MAPK1',
        'ERK5': 'MAPK7', 'FAK': 'PTK2', 'FER': 'FER', 'FES': 'FES',
        'FGFR1': 'FGFR1', 'FGFR2': 'FGFR2', 'FGFR3': 'FGFR3', 'FGFR4': 'FGFR4',
        'Fgr': 'FGR', 'Flt3': 'FLT3', 'Fyn': 'FYN', 'GSK3A': 'GSK3A',
        'GSK3B': 'GSK3B', 'Hck': 'HCK', 'HER2': 'ERBB2', 'HER3': 'ERBB3',
        'HER4': 'ERBB4', 'IGF1R': 'IGF1R', 'IKK': 'IKBKB', 'IKKalpha': 'CHUK',
        'IKKbeta': 'IKBKB', 'IRAK1': 'IRAK1', 'IRAK4': 'IRAK4', 'JAK1': 'JAK1',
        'JAK2': 'JAK2', 'JAK3': 'JAK3', 'JNK1': 'MAPK8', 'JNK2': 'MAPK9',
        'JNK3': 'MAPK10', 'KDR': 'KDR', 'LCK': 'LCK', 'LIMK1': 'LIMK1',
        'LIMK2': 'LIMK2', 'LKB1': 'STK11', 'Lyn': 'LYN', 'MAPKAPK2': 'MAPKAPK2',
        'MAPKAPK3': 'MAPKAPK3', 'MKK3': 'MAP2K3', 'MKK4': 'MAP2K4',
        'MKK6': 'MAP2K6', 'MKK7': 'MAP2K7', 'MLK1': 'MAP3K9', 'MLK2': 'MAP3K10',
        'MLK3': 'MAP3K11', 'MNK1': 'MKNK1', 'MNK2': 'MKNK2', 'MSK1': 'RPS6KA5',
        'MSK2': 'RPS6KA4', 'MST1': 'STK4', 'MST2': 'STK3', 'mTOR': 'MTOR',
        'NEK1': 'NEK1', 'NEK2': 'NEK2', 'NEK6': 'NEK6', 'NEK7': 'NEK7',
        'NEK9': 'NEK9', 'NIK': 'MAP3K14', 'NuaK1': 'NUAK1', 'p38alpha': 'MAPK14',
        'p38beta': 'MAPK11', 'p38delta': 'MAPK13', 'p38gamma': 'MAPK12',
        'PAK1': 'PAK1', 'PAK2': 'PAK2', 'PAK3': 'PAK3', 'PAK4': 'PAK4',
        'PAK5': 'PAK5', 'PAK6': 'PAK6', 'PDGFRalpha': 'PDGFRA',
        'PDGFRbeta': 'PDGFRB', 'PDK1': 'PDPK1', 'PKA': 'PRKACA',
        'PKB': 'AKT1', 'PKCalpha': 'PRKCA', 'PKCbeta': 'PRKCB',
        'PKCdelta': 'PRKCD', 'PKCepsilon': 'PRKCE', 'PKCeta': 'PRKCH',
        'PKCgamma': 'PRKCG', 'PKCiota': 'PRKCI', 'PKCmu': 'PRKD1',
        'PKCnu': 'PRKD3', 'PKCtheta': 'PRKCQ', 'PKCzeta': 'PRKCZ',
        'PKD': 'PRKD1', 'PKD2': 'PRKD2', 'PKD3': 'PRKD3', 'PKG': 'PRKG1',
        'PLK1': 'PLK1', 'PLK2': 'PLK2', 'PLK3': 'PLK3', 'PLK4': 'PLK4',
        'PRAK': 'MAPKAPK5', 'PRKX': 'PRKX', 'PYK2': 'PTK2B', 'RET': 'RET',
        'RIPK1': 'RIPK1', 'RIPK2': 'RIPK2', 'RIPK3': 'RIPK3', 'ROCK1': 'ROCK1',
        'ROCK2': 'ROCK2', 'RON': 'MST1R', 'RSK1': 'RPS6KA1', 'RSK2': 'RPS6KA3',
        'RSK3': 'RPS6KA2', 'RSK4': 'RPS6KA6', 'S6K1': 'RPS6KB1', 'S6K2': 'RPS6KB2',
        'SGK1': 'SGK1', 'SGK2': 'SGK2', 'SGK3': 'SGK3', 'SIK1': 'SIK1',
        'SIK2': 'SIK2', 'SIK3': 'SIK3', 'SRC': 'SRC', 'SRPK1': 'SRPK1',
        'SRPK2': 'SRPK2', 'SYK': 'SYK', 'TAK1': 'MAP3K7', 'TBK1': 'TBK1',
        'TEC': 'TEC', 'Tie1': 'TIE1', 'Tie2': 'TEK', 'TLK1': 'TLK1',
        'TLK2': 'TLK2', 'TrkA': 'NTRK1', 'TrkB': 'NTRK2', 'TrkC': 'NTRK3',
        'TSSK1': 'TSSK1B', 'TSSK2': 'TSSK2', 'TSSK3': 'TSSK3', 'TSSK4': 'TSSK4',
        'TSSK6': 'TSSK6', 'TTBK1': 'TTBK1', 'TTBK2': 'TTBK2', 'TTK': 'TTK',
        'TYK2': 'TYK2', 'ULK1': 'ULK1', 'ULK2': 'ULK2', 'ULK3': 'ULK3',
        'ULK4': 'ULK4', 'VRK1': 'VRK1', 'VRK2': 'VRK2', 'VRK3': 'VRK3',
        'WEE1': 'WEE1', 'WEE2': 'WEE2', 'WNK1': 'WNK1', 'WNK2': 'WNK2',
        'WNK3': 'WNK3', 'WNK4': 'WNK4', 'YES1': 'YES1', 'ZAP70': 'ZAP70',
        'ZIPK': 'DAPK3',
    }
    return [name_map.get(name, name) for name in kinase_list]

# 主执行 (无参数)
if __name__ == '__main__':
    print("GTEx 激酶-底物表达相关性分析 (v6 - 本地文件)")
    
    OUTPUT_DIR = 'aging_analysis/gtex'
    DATA_DIR = os.path.join(OUTPUT_DIR, 'data')
    PREDICTIONS_FILE = 'predictions/kinase_substrate_predictions.csv'
    MAPPING_FILE = 'mapping_ensp_to_epsd.csv'
    KINASE_LIST_FILE = 'model_kinase_list.txt'
    TOP_K = 100000
    
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    
    # Step 1: 激酶基因名 → GENCODE ID (通过 UniProt 中转)
    print("\n[Step 1/5] 激酶映射: 基因名 → UniProt → GENCODE ID...")
    kinase_names = load_kinase_list(KINASE_LIST_FILE)
    kinase_names = normalize_kinase_names(kinase_names)
    kinase_gencode_map = kinase_names_to_gencode(kinase_names)
    logging.info("  映射成功: %d/%d", len(kinase_gencode_map), len(kinase_names))
    
    # 保存
    pd.DataFrame(list(kinase_gencode_map.items()), columns=['kinase', 'gencode_id']).to_csv(
        os.path.join(DATA_DIR, 'kinase_gencode_mapping.csv'), index=False
    )
    
    # Step 2: 底物 EPSD_ID → ENSP_ID → ENSG_ID (从 CoPheeKSA 获取)
    print("\n[Step 2/5] 底物映射: EPSD_ID → ENSP_ID → ENSG_ID (CoPheeKSA)...")
    
    # 2a. EPSD → ENSP (从 mapping 文件)
    # epsd_to_ensp = get_epsd_to_ensp_reverse(MAPPING_FILE)
    # logging.info("  EPSD→ENSP: %d 条", len(epsd_to_ensp))
    
    # # 2b. ENSP → ENSG (从 CoPheeKSA 文件直接读取)
    # ensp_to_ensg = load_ensg_from_copheeksa(
    #     pos_file='CoPheeKSA/positive_KSA.csv',
    #     neg_file='CoPheeKSA/negative_KSA.csv'
    # )
    
    epsd_to_ensp, ensp_to_ensg = load_substrate_mapping()

    # 2c. 构建完整链: EPSD → ENSP → ENSG (底物 GENCODE map 用 ensp 做 key)
    substrate_gencode_map = {}  # ensp → ensg (带版本号)
    for epsd, ensp in epsd_to_ensp.items():
        ensg = ensp_to_ensg.get(ensp, '')
        substrate_gencode_map[ensp] = ensg
    
    mapped = sum(1 for v in substrate_gencode_map.values() if v)
    logging.info("  EPSD→ENSP→ENSG 完整链路: %d/%d", mapped, len(substrate_gencode_map))
    
    # 保存底物映射
    substrate_rows = []
    for epsd, ensp in epsd_to_ensp.items():
        ensg = ensp_to_ensg.get(ensp, '')
        substrate_rows.append({'epsd_id': epsd, 'ensp_id': ensp, 'ensg_id': ensg})
    pd.DataFrame(substrate_rows).to_csv(
        os.path.join(DATA_DIR, 'substrate_gencode_mapping.csv'), index=False
    )
    
    # Step 3: 构建激酶-底物对 (从所有预测结果)
    print("\n[Step 3/5] 构建激酶-底物对 (从所有预测结果)...")
    ks_pairs = build_ks_pairs_from_predictions(PREDICTIONS_FILE, epsd_to_ensp, top_k=TOP_K)
    
    if len(ks_pairs) == 0:
        print("✗ 错误: 没有构建出任何对!")
        exit(1)
    
    # Step 4: 从本地文件读取表达数据
    print("\n[Step 4/5] 从本地文件读取 GTEx 表达数据...")
    
    # 收集所有需要提取的 GENCODE ID
    all_gencode_ids = set()
    for pair in ks_pairs:
        kg = kinase_gencode_map.get(pair['kinase'], '')
        sg = substrate_gencode_map.get(pair['substrate_ensp'], '')
        if kg:
            all_gencode_ids.add(kg)
        if sg:
            all_gencode_ids.add(sg)
    
    all_gencode_ids = list(all_gencode_ids)
    all_gencode_ids = [g for g in all_gencode_ids if g]
    logging.info("  需要提取 %d 个基因", len(all_gencode_ids))
    
    expr_df, expr_matrix = load_local_gtex_expression(
        all_gencode_ids,
        data_dir='expression_matrices/GTEx_Analysis_v11_eQTL_expression_matrices',
        output_dir=DATA_DIR,
        max_tissues=30  # 限制组织数量避免内存过大
    )
    
    if expr_matrix is None:
        print("✗ 错误: 表达数据下载失败!")
        exit(1)
    
    # Step 5: 计算相关性
    print("\n[Step 5/5] 计算表达相关性...")
    correlation_results = calculate_correlations(
        expr_matrix, ks_pairs,
        kinase_gencode_map, substrate_gencode_map
    )
    
    if len(correlation_results) == 0:
        print("✗ 错误: 没有成功计算任何相关性!")
        exit(1)
    
    corr_file = os.path.join(OUTPUT_DIR, 'gtex_correlation_results.csv')
    correlation_results.to_csv(corr_file, index=False)
    logging.info("  结果已保存: %s", corr_file)
    logging.info("  形状: %s", correlation_results.shape)
    
    # 摘要
    print("\n" + "="*60)
    print("✓ 分析完成!")
    print("="*60)
    sig = correlation_results['significant'].sum() if 'significant' in correlation_results.columns else 0
    print(f"  激酶-底物对: {len(correlation_results)}")
    print(f"  显著对 (FDR<0.05): {sig}")
    print(f"  输出: {OUTPUT_DIR}")
