#!/usr/bin/env python3
"""
aging_analysis_step2_geo.py - GEO 衰老分析 Step 2（多数据集版）

对 geo_priority_ids.txt 列出的 GEO 衰老数据集，计算每个基因的
表达量与样本年龄的 Spearman 相关性，输出（均在 aging_analysis/geo/data/）：
  {GSE}_age_correlation.csv  基因级相关性（含组织分组与 FDR）
  {GSE}_age_info.csv         样本年龄/组织元数据
  geo_step2_manifest.csv     每个数据集的处理状态汇总

数据来源两类：
  1. SOFT family 文件内含表达值（芯片）：GEOparse 读取；多平台系列按 GSM
     平台拆分分析，组名以平台编号为后缀；
  2. RNA-seq 系列 SOFT 无表达值：按 SUPPL_DATASETS 配置读取
     data/{GSE}_suppl/ 下的补充计数文件，与 GSM 关联（strain_compartment
     模式为供体级聚合，rep 多列合并到代表 GSM），低表达过滤后 CPM+log2。

用法：
  python aging_analysis/geo/aging_analysis_step2_geo.py             # 处理优先级清单
  python aging_analysis/geo/aging_analysis_step2_geo.py --gse GSE5086 --gse GSE61260
  python aging_analysis/geo/aging_analysis_step2_geo.py --list

说明：GSE8479/GSE11882/GSE133815 的旧结果仍在 data/ 下，可用
  --gse 单独重跑；默认不重复处理。
"""

import argparse
from datetime import datetime
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

try:
    import GEOparse
except ImportError:
    GEOparse = None

try:
    from statsmodels.stats.multitest import multipletests
except ImportError:
    multipletests = None


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GEO_DIR = PROJECT_ROOT / 'aging_analysis/geo'
DATA_DIR = GEO_DIR / 'data'
RESULT_DIR = DATA_DIR          # 按计划 §2.1：结果与 data 同目录，供 load_geo_age_results 读取
LOG_DIR = GEO_DIR / 'logs'
IDS_FILE = GEO_DIR / 'geo_priority_ids.txt'
DOWNLOAD_MANIFEST = DATA_DIR / 'geo_download_manifest.csv'

MIN_SAMPLES = 10          # 每组最少样本数
AGE_MIN, AGE_MAX = 0, 120 # 年龄合理范围

# 重复测量数据集：只保留匹配标题正则的样本（计划 6.9 要求仅用训练前基线）
_KEEP_PRE = re.compile(r'(?i)(?:^|[ _\-])pre(?:[ _\-]|$)')
KEEP_TITLE_FILTER = {
    'GSE47881': _KEEP_PRE,   # AC033_pre-training
    'GSE28422': _KEEP_PRE,   # T1_Pre_Male_Young (...)
}
# 需要额外输出探针级结果的数据集（旧平台溯源用）
EXTRA_PROBE_LEVEL = {'GSE8479'}
# 二分类年龄标签 → 数值编码
YOUNG_LABEL = re.compile(r'(?i)young|juvenile|child')
OLD_LABEL = re.compile(r'(?i)old|elder|senior|aged')
GENE_SYMBOL_COLUMNS = [   # 各平台注释表中基因符号列的候选名（按优先级）
    'Gene Symbol', 'Gene symbol', 'gene_symbol', 'Gene Symbol (from ensEMBL)',
    'SYMBOL', 'Symbol', 'symbol', 'GENESYMBOL', 'GENE SYMBOL', 'Gene assignment',
    'gene_assignment',
]
# 列值内多基因分隔符：Affymetrix ' /// '，Illumina '|'，部分平台 ';'
MULTI_GENE_SPLIT = re.compile(r'\s*(?:///|\||;)\s*')


def _gene_assignment_symbol(raw):
    """Agilent `gene_assignment` 值取符号：首个 assignment 的第二段。

    值形如 `accession // SYMBOL // 描述 // cytoband // EntrezID /// 下一 assignment`，
    缺失为 `---`。
    """
    first = re.split(r'\s*///\s*', str(raw))[0]
    parts = [p.strip() for p in re.split(r'\s*//\s*', first)]
    if (len(parts) >= 2 and parts[0] not in ('', '---')
            and parts[1] and parts[1] != '---'):
        return parts[1]
    return ''

# ─────────────────────────────────────────────────────────
# RNA-seq 数据集：补充文件 → 表达矩阵 → GSM 关联配置
#   join='title':            补充列名（去后缀）== GSM title
#   join='strain_compartment': 用 (株系代号, MEP/LEP) 复合键关联
#   join='auto':             title 全文 → title 唯一 token → 附件文件名 → GSM 编号，依次匹配；
#                           join_order 可再按序列号（如 Sample(\d+)）对应 gse.gsms 顺序
#   ensg_to_symbol:         行 ID 是 ENSG，需要外部符号映射（缓存文件）
#   reporter_to_symbol:     行 ID 是探针号时用 mygene reporter 补映射
#   pre_normalized:         矩阵已是归一化 log 尺度，跳过 CPM+log2 与低表达过滤
# ─────────────────────────────────────────────────────────

SUPPL_DATASETS = {
    'GSE164471': {
        'file': 'GSE164471_suppl/GSE164471_GESTALT_Muscle_ENSG_counts_annotated.csv.gz',
        'id_col': 'Tracking_ID',
        'symbol_col_search': r'Gene Name\s*$',
        'join': 'title',
        'column_strip_suffix': '_COUNT',
    },
    'GSE193141': {
        'file': 'GSE193141_suppl/GSE193141_rna_counts_011622.csv.gz',
        'id_col': 'Geneid',
        'symbol_col_exact': 'GeneSymbol',
        'join': 'title',
    },
    'GSE182338': {
        'file': 'GSE182338_suppl/GSE182338_LEP_MEP_raw_counts_matrix.csv.gz',
        'id_col': None,               # 首列为无名列（ENSG）
        'ensg_to_symbol': True,
        'join': 'strain_compartment',
    },
    'GSE61260': {
        'file': 'GSE61260_suppl/GSE61260_datLiverNormalizedExpr.csv.gz',
        'id_col': None,
        'join': 'auto',
        'join_order': r'Sample(\d+)',
        'pre_normalized': True,
        'reporter_to_symbol': True,
    },
    'GSE141255': {
        'file': 'GSE141255_suppl/GSE141255_normalized_data.txt.gz',
        'id_col': None,
        'sep': '\t',
        'join': 'auto',
        'pre_normalized': True,
        'reporter_to_symbol': True,
    },
}

ENSG_SYMBOL_CACHE = DATA_DIR / 'ensg_to_symbol_map.csv'
REPORTER_SYMBOL_CACHE = DATA_DIR / 'reporter_to_symbol_map.csv'


def _looks_like_symbol(s):
    s = str(s).strip()
    return not re.match(r'ENSG?\d', s) and bool(re.fullmatch(r'[A-Z][A-Za-z0-9@.#\-]{0,18}', s))


# ─────────────────────────────────────────────────────────
# 元数据解析
# ─────────────────────────────────────────────────────────

def _metadata_list(gsm, key):
    val = gsm.metadata.get(key, [])
    if isinstance(val, (list, tuple)):
        return [str(v) for v in val]
    return [str(val)] if val else []


def parse_age_value(raw):
    """从 'age: 65' / 'Age(yrs.): 34' / 'age: 45.1279' 提取数值年龄。

    返回 float 或 None。分类值（Young/Old）返回 None。
    """
    m = re.search(r'(\d+(?:\.\d+)?)', str(raw))
    if not m:
        return None
    try:
        val = float(m.group(1))
    except ValueError:
        return None
    if AGE_MIN <= val <= AGE_MAX:
        return val
    return None


def parse_sample_meta(gsm):
    """解析单个 GSM：返回 {gsm, title, age, age_label, tissue, region, platform}。

    年龄取值顺序：characteristics 中键含 'age' 的字段（跳过 'age group'）→
    source_name/title 中的 "NN yr/years" → source_name/description/title 中的
    young/old 标签（记入 age_label，供二分类编码）。
    """
    title = (_metadata_list(gsm, 'title') or [''])[0].strip()
    platform = (_metadata_list(gsm, 'platform_id') or [''])[0].strip()
    age = None
    age_label = ''
    tissue = ''
    region = ''

    for char in _metadata_list(gsm, 'characteristics_ch1'):
        if ':' not in char:
            continue
        key, _, value = char.partition(':')
        key = key.strip().lower()
        value = value.strip()
        if 'age' in key:
            if age is None and 'group' not in key:
                age = parse_age_value(value)
                if age is None and value:
                    age_label = value
        elif key in ('tissue', 'organism part', 'organ'):
            if not tissue:
                tissue = value
        elif key in ('brain region', 'region', 'cell type'):
            if not region:
                region = value

    if not region:
        m = re.search(r'\b(LEP|MEP)\b', title)
        if m:
            region = m.group(1)

    if age is None:
        source_name = (_metadata_list(gsm, 'source_name_ch1') or [''])[0].strip()
        for text in (source_name, title):
            m = re.search(r'(\d{1,3})\s*(?:yrs?|years?|yo)\b', text, re.IGNORECASE)
            if not m:
                m = re.search(r'age[\s_]*(\d{1,3})', text, re.IGNORECASE)
            if m:
                age = parse_age_value(m.group(1))
                if age is not None:
                    break

    if age is None and not age_label:
        texts = _metadata_list(gsm, 'source_name_ch1') + \
            _metadata_list(gsm, 'description') + [title]
        for text in texts:
            if YOUNG_LABEL.search(text):
                age_label = 'young'
                break
            if OLD_LABEL.search(text):
                age_label = 'old'
                break

    return {
        'gsm': gsm.name,
        'title': title,
        'age': age,
        'age_label': age_label,
        'tissue': tissue,
        'region': region,
        'platform': platform,
    }


# ─────────────────────────────────────────────────────────
# 表达矩阵构建
# ─────────────────────────────────────────────────────────

def load_series(gse_id):
    """读取本地缓存（family soft 优先，其次 series_matrix），不触发下载。"""
    patterns = [f'{gse_id}_family.soft', f'{gse_id}_family.soft.gz',
                f'{gse_id}*series_matrix.txt*', f'{gse_id}*series_matrix.txt.gz*']
    candidates = []
    for pat in patterns:
        candidates.extend(p for p in DATA_DIR.glob(pat) if p.is_file())
        sub = DATA_DIR / gse_id
        if sub.is_dir():
            candidates.extend(p for p in sub.rglob(pat) if p.is_file())
        if candidates:
            break
    if not candidates:
        raise FileNotFoundError(f'{DATA_DIR} 中未找到 {gse_id} 的缓存文件')
    return GEOparse.get_GEO(filepath=str(candidates[0]), destdir=str(DATA_DIR), silent=True)


def build_probe_symbol_map(gse, gpl_id=None):
    """构建 探针→基因符号 映射。gpl_id 指定时只取该平台。返回 (dict, 说明列表)。"""
    mapping = {}
    notes = []
    for cur_id, gpl in gse.gpls.items():
        if gpl_id and cur_id != gpl_id:
            continue
        table = gpl.table
        if table is None or table.empty:
            notes.append(f'{cur_id}: 无注释表')
            continue
        id_col = next((c for c in ('ID', 'ID_REF') if c in table.columns), None)
        sym_col = next((c for c in GENE_SYMBOL_COLUMNS if c in table.columns), None)
        if id_col is None or sym_col is None:
            notes.append(f'{cur_id}: 未找到 ID/Gene Symbol 列 (cols={list(table.columns)[:8]}...)')
            continue
        n = 0
        for probe, sym in zip(table[id_col].astype(str), table[sym_col]):
            if pd.isna(sym):
                continue
            sym = str(sym).strip()
            if not sym or sym in ('--', '---', 'NONE', 'null'):
                continue
            if re.search(r'gene.?assignment', str(sym_col), re.IGNORECASE):
                sym = _gene_assignment_symbol(sym)
                if not sym:
                    continue
            else:
                sym = MULTI_GENE_SPLIT.split(sym)[0].strip()
            if sym and not sym.upper().startswith(('AFFX', 'CONTOL')):
                mapping[probe] = sym
                n += 1
        notes.append(f'{cur_id}: 用列 [{sym_col}] 映射 {n} 个探针')
    return mapping, notes


def expr_from_soft(gse, meta_df):
    """芯片数据：SOFT VALUE → 基因级矩阵（探针按符号取均值）。

    多平台系列按 GSM 平台拆分：每个平台用自身探针集切片、自身 GPL 做映射，
    返回 ({平台: 基因矩阵}, {平台: 探针矩阵}, 是否基因映射, 说明列表)。
    """
    full = gse.pivot_samples('VALUE')          # probes × samples（多平台时行集为并集）
    if full.empty:
        raise ValueError('SOFT 中没有 VALUE 表达矩阵')
    sample_cols = [c for c in full.columns if c in meta_df.index]
    full = full[sample_cols]

    platforms = (meta_df['platform'].astype(str) if 'platform' in meta_df.columns
                 else pd.Series('unknown', index=meta_df.index))
    gene_dfs, probe_dfs, notes = {}, {}, []
    mapped_flags = []
    for gpl_id in platforms.unique():
        cols = [c for c in meta_df.index[platforms == gpl_id] if c in full.columns]
        if not cols:
            continue
        gsm0 = gse.gsms.get(cols[0])
        if gsm0 is not None and 'ID_REF' in getattr(gsm0, 'table', pd.DataFrame()).columns:
            id_refs = set(gsm0.table['ID_REF'].astype(str))
        else:
            id_refs = set(full.index.astype(str))
        sub = full.loc[full.index.astype(str).isin(id_refs), cols]
        probe_dfs[gpl_id] = sub
        probe_map, pl_notes = build_probe_symbol_map(gse, gpl_id)
        notes.extend(pl_notes)
        if not probe_map:
            gene_dfs[gpl_id] = sub
            mapped_flags.append(False)
            logging.info('  [%s] 探针→基因映射为空，保留探针级结果（%d 探针 × %d 样本）',
                         gpl_id, sub.shape[0], sub.shape[1])
            continue
        gene_labels = sub.index.astype(str).map(probe_map)
        mapped_mask = pd.notna(gene_labels)
        if not mapped_mask.any():
            gene_dfs[gpl_id] = sub
            mapped_flags.append(False)
            logging.info('  [%s] 映射后无剩余探针，保留探针级结果（%d 探针 × %d 样本）',
                         gpl_id, sub.shape[0], sub.shape[1])
            continue
        mapped = sub[mapped_mask].copy()
        mapped['gene'] = gene_labels[mapped_mask]
        gene_dfs[gpl_id] = mapped.groupby('gene')[cols].mean()
        mapped_flags.append(True)
        logging.info('  [%s] 探针 %d → 基因 %d（映射覆盖 %.1f%%，样本 %d）',
                     gpl_id, sub.shape[0], gene_dfs[gpl_id].shape[0],
                     100 * len(mapped) / len(sub), len(cols))
    if not gene_dfs:
        raise ValueError('各平台均无可用样本')
    return gene_dfs, probe_dfs, all(mapped_flags), notes


def fetch_mygene_symbols(ids, scopes, cache_file, label):
    """任意键空间→gene_symbol。优先读本地缓存；缺失部分 mygene 在线补齐并写回缓存。

    在线失败不致命：返回已有部分，未映射的 ID 原样保留为行名。
    """
    cached = {}
    if cache_file.exists():
        try:
            cdf = pd.read_csv(cache_file, dtype=str)
            cached = dict(zip(cdf.iloc[:, 0], cdf.iloc[:, 1]))
        except (OSError, KeyError, ValueError) as exc:
            logging.warning('  %s 缓存不可用: %s', label, exc)
    missing = [str(e) for e in ids if str(e) not in cached]
    if not missing:
        return cached
    try:
        import mygene
        logging.info('  mygene 补齐 %d 个 %s→symbol ...', len(missing), label)
        mg = mygene.MyGeneInfo()
        hits = mg.querymany(missing, scopes=scopes, fields='symbol',
                            species='human', as_dataframe=False)
        added = 0
        for hit in hits:
            q, s = hit.get('query'), hit.get('symbol')
            if q and s and not hit.get('notfound'):
                cached[str(q)] = str(s)
                added += 1
        logging.info('  在线补齐 %d 个', added)
        if added:
            pd.DataFrame({label: list(cached), 'symbol': list(cached.values())}).to_csv(
                cache_file, index=False)
    except Exception as exc:
        logging.warning('  %s 在线映射失败（%s），相关行保留原 ID', label, exc)
    return cached


def fetch_ensg_symbols(ensg_ids):
    return fetch_mygene_symbols(ensg_ids, 'ensembl.gene', ENSG_SYMBOL_CACHE, 'ENSG')


def fetch_reporter_symbols(probe_ids):
    return fetch_mygene_symbols(probe_ids, 'reporter', REPORTER_SYMBOL_CACHE, 'reporter')


def expr_from_suppl(gse_id, cfg, gse, meta_df):
    """RNA-seq：读补充计数/表达文件，关联 GSM，CPM log2 标准化。"""
    path = DATA_DIR / cfg['file']
    if not path.exists():
        raise FileNotFoundError(f'缺少补充文件: {path}')
    df = pd.read_csv(path, index_col=cfg['id_col'] if cfg['id_col'] else 0,
                     sep=cfg.get('sep', ','))
    ids = df.index.astype(str)

    # 基因符号必须在数值化之前提取（符号列是文本）
    symbol_map = {}
    if cfg.get('symbol_col_exact'):
        col = cfg['symbol_col_exact']
        if col in df.columns:
            symbol_map = dict(zip(ids, df[col]))
    elif cfg.get('symbol_col_search'):
        col = next((c for c in df.columns
                    if re.search(cfg['symbol_col_search'], str(c))), None)
        if col is not None:
            symbol_map = dict(zip(ids, df[col]))
        else:
            logging.warning('  未找到 %r 匹配符号列', cfg['symbol_col_search'])
    if not symbol_map and not cfg.get('symbol_col_exact') and not cfg.get('symbol_col_search'):
        for col in df.columns:
            if re.search(r'symbol', str(col), re.IGNORECASE):
                vals = df[col].dropna().astype(str).str.strip()
                vals = vals[~vals.isin(('', 'nan', 'None', '---'))]
                if len(vals) and vals.map(_looks_like_symbol).mean() >= 0.5:
                    symbol_map = dict(zip(ids, df[col]))
                    logging.info('  用注释列 [%s] 映射 %d 行', col, len(symbol_map))
                    break
    if cfg.get('ensg_to_symbol'):
        symbol_map = {i: s for i, s in symbol_map.items() if isinstance(s, str) and s}
        online = fetch_ensg_symbols(set(ids) - set(symbol_map))
        symbol_map.update(online)

    df = df.apply(pd.to_numeric, errors='coerce')

    if cfg['join'] == 'title':
        suffix = cfg.get('column_strip_suffix', '')
        title_to_gsm = dict(zip(meta_df['title'].astype(str), meta_df.index))
        def col_key(c):
            c = str(c)
            if suffix and c.endswith(suffix):
                c = c[:-len(suffix)]
            return title_to_gsm.get(c)
        matched = {c: col_key(c) for c in df.columns if col_key(c)}
    elif cfg['join'] == 'strain_compartment':
        # 菌株段固定在 parts[1]（RNA 批次在 parts[2]），覆盖
        # "14882_71C_MEP_.."、"25391_RNA_C002R_MEP_.."、"33686_112R_org_MEP_.."、
        # "27005_112R_MEP_.." 四类列名；同键多列（rep）合并到代表 GSM，供体级聚合
        def supp_key(c):
            parts = str(c).split('_')
            comp = next((p for p in parts if p in ('MEP', 'LEP')), None)
            if comp is None:
                return None
            i = parts.index(comp)
            j = 1 if len(parts) < 2 or parts[1].upper() != 'RNA' else 2
            if j >= i:
                return None
            return (parts[j].upper(), comp)
        def gsm_key(title):
            parts = str(title).upper().split()
            comp = next((p for p in ('MEP', 'LEP') if p in parts), None)
            if parts and comp:
                return (parts[0], comp)
            return None
        by_key = {}
        for title, gsm_id in zip(meta_df['title'], meta_df.index):
            k = gsm_key(title)
            if k:
                by_key.setdefault(k, []).append(gsm_id)
        matched = {}
        for c in df.columns:
            k = supp_key(c)
            ids = by_key.get(k, []) if k else []
            if ids:
                matched[c] = ids[0]
    elif cfg['join'] == 'auto':
        title_map, token_map, stem_map = {}, {}, {}
        for title, gsm_id in zip(meta_df['title'].astype(str), meta_df.index):
            title_map.setdefault(title, gsm_id)
            for tok in set(re.findall(r'[A-Za-z0-9._-]{4,}', title)):
                token_map.setdefault(tok, set()).add(gsm_id)
        for name, gsm in getattr(gse, 'gsms', {}).items() if gse else []:
            for f in _metadata_list(gsm, 'supplementary_file_1'):
                stem = re.sub(r'\.(?:CEL|Grn\.idat|Red\.idat)\.gz$',
                              '', str(f).rsplit('/', 1)[-1], flags=re.IGNORECASE)
                stem = re.sub(r'^GSM\d+_', '', stem)
                if stem:
                    stem_map[stem] = name
        token_unique = {t: next(iter(gs)) for t, gs in token_map.items() if len(gs) == 1}
        matched = {}
        modes = {'title': 0, 'token': 0, 'stem': 0, 'gsm': 0, 'order': 0}
        for c in df.columns:
            cs = str(c)
            if cs in title_map:
                matched[c] = title_map[cs]
                modes['title'] += 1
            elif cs in token_unique:
                matched[c] = token_unique[cs]
                modes['token'] += 1
            elif cs in stem_map:
                matched[c] = stem_map[cs]
                modes['stem'] += 1
            elif cs in meta_df.index:
                matched[c] = cs
                modes['gsm'] += 1
        n_col = sum(modes.values())
        if cfg.get('join_order') and n_col < len(df.columns):
            serial = re.compile(cfg['join_order'])
            gsm_order = list(getattr(gse, 'gsms', {}).keys()) if gse else list(meta_df.index)
            used = set(matched.values())
            for c in df.columns:
                if c in matched:
                    continue
                mm = serial.fullmatch(str(c))
                if mm and 1 <= int(mm.group(1)) <= len(gsm_order):
                    target = gsm_order[int(mm.group(1)) - 1]
                    if target in used:
                        continue
                    matched[c] = target
                    used.add(target)
                    modes['order'] += 1
        logging.info('  auto 关联命中: %s / %d 列', modes, len(df.columns))
    else:
        raise ValueError(f'未知 join 模式: {cfg["join"]}')

    if not matched:
        raise ValueError('补充文件列与 GSM 无法关联（0 列匹配）')
    n_gsms = len(set(matched.values()))
    logging.info('  补充列 %d / %d 合并到 %d 个 GSM', len(matched), len(df.columns), n_gsms)

    mat = df[list(matched)].rename(columns=matched)
    mat = mat.T.groupby(level=0).mean().T   # 同一 GSM 多列时合并
    if mat.empty:
        raise ValueError('关联后无剩余样本')

    # CPM 标准化前过滤低表达基因，再 log2
    if cfg.get('pre_normalized'):
        logging.info('  样本 %d，矩阵已归一化（log 尺度），保留 %d 行原值',
                     mat.shape[1], len(mat))
    else:
        totals = mat.sum(axis=0).replace(0, np.nan)
        cpm = mat / totals * 1e6
        min_detect = max(1, int(np.ceil(mat.shape[1] / 2)))
        keep = (cpm >= 1).sum(axis=1) >= min_detect
        if not keep.any():
            keep = pd.Series(True, index=mat.index)
        logging.info('  样本 %d，文库大小中位 %.3g；过滤后保留 %d / %d 行（CPM>=1 于至少 %d 样本）',
                     mat.shape[1], float(np.nanmedian(totals)), int(keep.sum()),
                     len(mat), min_detect)
        mat = np.log2(cpm[keep] + 1)

    ids = mat.index.astype(str)
    if symbol_map:
        genes = [str(symbol_map[i]) if i in symbol_map and pd.notna(symbol_map[i])
                 and str(symbol_map[i]).strip() else str(i) for i in ids]
        mapped = True
    else:
        frac_symbol = (sum(_looks_like_symbol(i) for i in ids) / len(ids)) if len(ids) else 0.0
        if frac_symbol >= 0.5:
            genes = list(ids)
            mapped = True
        elif cfg.get('reporter_to_symbol'):
            reporter_map = fetch_reporter_symbols(set(ids))
            genes = [str(reporter_map.get(i, i)) for i in ids]
            n_hit = sum(1 for i in ids if i in reporter_map)
            logging.info('  reporter 映射 %d / %d 行', n_hit, len(ids))
            mapped = n_hit * 2 >= len(ids)
        else:
            genes = list(ids)
            mapped = False
    mat.index = genes
    gene_df = mat.groupby(level=0).mean()
    if not mapped:
        logging.warning('  无基因符号映射，输出行 ID 保持原样')
    return {'': gene_df}, mapped, [f'suppl: {cfg["file"]}']


# ─────────────────────────────────────────────────────────
# 相关性计算
# ─────────────────────────────────────────────────────────

def spearman_matrix(gene_expr, ages):
    """对 基因×样本 矩阵与年龄向量做逐基因 Spearman。

    先按基因 rank，再与 rank(age) 求 Pearson，结果与逐基因
    scipy.spearmanr 一致；p 值用 t 分布解析式。
    """
    X = np.asarray(gene_expr.values, dtype=float)
    ok = ~np.isnan(X).any(axis=0)
    X, ages_ok = X[:, ok], np.asarray(ages, dtype=float)[ok]
    n = len(ages_ok)
    if n < MIN_SAMPLES:
        return pd.DataFrame()
    # 每基因在样本轴上转秩，再与转秩后的年龄求 Pearson == Spearman
    Xr = stats.rankdata(X, axis=1)
    ar = stats.rankdata(ages_ok)
    Xc = Xr - Xr.mean(axis=1, keepdims=True)
    ac = ar - ar.mean()
    sx = np.sqrt((Xc ** 2).sum(axis=1))
    sy = np.sqrt((ac ** 2).sum())
    with np.errstate(invalid='ignore', divide='ignore'):
        r = (Xc * ac).sum(axis=1) / np.where(sx == 0, np.nan, sx * sy)
        tstat = r * np.sqrt((n - 2) / np.clip(1 - r ** 2, 1e-12, None))
        p = 2 * stats.t.sf(np.abs(tstat), df=n - 2)
    return pd.DataFrame({
        'gene': list(gene_expr.index),
        'spearman_r': r,
        'spearman_p': p,
        'n_samples': n,
    })


def process_gene_age(gene_df, meta_df, group_tag=''):
    """按 组织(+分区) 分组计算相关性并做组内 BH-FDR。

    group_tag 非空时追加到组名（多平台拆分时区分平台）。
    """
    results = []
    meta_valid = meta_df.dropna(subset=['age'])
    has_tissue = bool((meta_valid.get('tissue', pd.Series(dtype=str))
                       .astype(str).ne('')).any())
    if has_tissue:
        groups = meta_valid.groupby(meta_valid['tissue'].replace('', 'unknown')
                                    + '|' + meta_valid['region'].replace('', '-'))
    else:
        groups = [('whole_series', meta_valid)]
    for gname, gmeta in groups:
        if group_tag:
            gname = f'{gname}|{group_tag}'
        cols = [c for c in gmeta.index if c in gene_df.columns]
        if len(cols) < MIN_SAMPLES:
            logging.info('  组 %s 样本不足(%d)，跳过', gname, len(cols))
            continue
        sub = gene_df[cols]
        res = spearman_matrix(sub, gmeta.loc[cols, 'age'].astype(float).values)
        if res.empty:
            continue
        res = res.dropna(subset=['spearman_r'])
        res.insert(1, 'tissue', gname)
        results.append(res)

    if not results:
        return pd.DataFrame()
    out = pd.concat(results, ignore_index=True)
    if multipletests is None:
        logging.warning('  statsmodels 不可用：spearman_fdr 置 NaN、significant 置 False')
        out['spearman_fdr'] = np.nan
        out['significant'] = False
        return out
    out['spearman_fdr'] = np.nan
    out['significant'] = False
    for _, idx in out.groupby('tissue').groups.items():
        reject, q, _, _ = multipletests(out.loc[idx, 'spearman_p'].values, method='fdr_bh')
        out.loc[idx, 'spearman_fdr'] = q
        out.loc[idx, 'significant'] = reject
    return out


# ─────────────────────────────────────────────────────────
# 数据集调度
# ─────────────────────────────────────────────────────────

def binary_age_map(metas):
    """数值年龄全缺失时，尝试把两档分类标签编码为 0/1。

    要求恰好两个标签，一档命中 YOUNG_LABEL、另一档命中 OLD_LABEL；
    否则返回 None。
    """
    labels = sorted({v for v in metas['age_label'] if v})
    if len(labels) != 2:
        return None
    young = [l for l in labels if YOUNG_LABEL.search(l)]
    old = [l for l in labels if OLD_LABEL.search(l)]
    if len(young) == 1 and len(old) == 1 and young[0] != old[0]:
        return {young[0]: 0.0, old[0]: 1.0}
    return None


def process_dataset(gse_id):
    record = {'gse_id': gse_id, 'status': '', 'reason': '', 'mode': '',
              'n_gsm': 0, 'n_aged': 0, 'n_categorical': 0, 'binary_age': '',
              'n_groups': 0, 'n_genes': 0, 'n_sig': 0, 'gene_mapped': ''}
    gse = load_series(gse_id)
    metas = pd.DataFrame([parse_sample_meta(gsm) for gsm in gse.gsms.values()])
    if metas.empty:
        raise ValueError('系列中没有 GSM')
    metas = metas.set_index('gsm')
    record['n_gsm'] = len(metas)

    flt = KEEP_TITLE_FILTER.get(gse_id)
    if flt is not None:
        keep = metas['title'].astype(str).apply(lambda t: bool(flt.search(t)))
        logging.info('  标题基线过滤: 保留 %d/%d', int(keep.sum()), len(metas))
        metas = metas[keep]

    record['n_aged'] = int(metas['age'].notna().sum())
    n_cat = int(((metas['age'].isna()) & (metas['age_label'] != '')).sum())
    record['n_categorical'] = n_cat
    if record['n_aged'] < MIN_SAMPLES:
        bmap = binary_age_map(metas)
        if bmap is None:
            unparsed = metas[metas['age'].isna()]
            for row in list(unparsed.itertuples())[:5]:
                logging.info('  未解析样本: %s title=%r label=%r',
                             row.Index, row.title, row.age_label)
            raise ValueError(
                f"有效数值年龄样本不足（{record['n_aged']}/{len(metas)}，"
                f"分类标签 {n_cat}，无法二值编码）")
        metas['age'] = metas['age_label'].map(bmap)
        record['binary_age'] = f"{list(bmap)[0]}=0/{list(bmap)[1]}=1"
        record['n_aged'] = int(metas['age'].notna().sum())
        logging.info('  分类年龄二值编码: %s（%d 样本）', record['binary_age'], record['n_aged'])

    metas.to_csv(RESULT_DIR / f'{gse_id}_age_info.csv')

    if gse_id in SUPPL_DATASETS:
        record['mode'] = 'suppl'
        gene_dfs, gene_mapped, notes = expr_from_suppl(gse_id, SUPPL_DATASETS[gse_id], gse, metas)
        probe_dfs = {}
    else:
        record['mode'] = 'soft'
        gene_dfs, probe_dfs, gene_mapped, notes = expr_from_soft(gse, metas)
    for note in notes:
        logging.info('  %s', note)
    record['gene_mapped'] = gene_mapped

    multi = len(gene_dfs) > 1
    parts = []
    for key, gene_df in gene_dfs.items():
        sub_metas = metas[metas['platform'].astype(str) == key] if multi else metas
        res = process_gene_age(gene_df, sub_metas, group_tag=key if multi else '')
        if not res.empty:
            parts.append(res)
    if not parts:
        raise ValueError('没有任何分组达到最小样本数')
    out = pd.concat(parts, ignore_index=True)
    out = out.sort_values('spearman_p').reset_index(drop=True)
    out.to_csv(RESULT_DIR / f'{gse_id}_age_correlation.csv', index=False)

    if gse_id in EXTRA_PROBE_LEVEL and probe_dfs:
        probe_parts = []
        for key, probe_df in probe_dfs.items():
            sub_metas = metas[metas['platform'].astype(str) == key] if multi else metas
            res = process_gene_age(probe_df, sub_metas, group_tag=key if multi else '')
            if not res.empty:
                probe_parts.append(res)
        if probe_parts:
            probe_out = pd.concat(probe_parts, ignore_index=True)
            probe_out = probe_out.sort_values('spearman_p').reset_index(drop=True)
            probe_out.to_csv(RESULT_DIR / f'{gse_id}_age_correlation_probe_level.csv',
                             index=False)

    record.update(status='completed', n_groups=out['tissue'].nunique(),
                  n_genes=len(out), n_sig=int(out['significant'].sum()))
    logging.info('  p<0.05: %d / FDR<0.05: %d（便于新旧对比）',
                 int((out['spearman_p'] < 0.05).sum()), int(out['significant'].sum()))
    return record


def read_ids(args):
    if args.gse:
        ids = []
        for g in args.gse:
            g = g.strip().upper()
            if not re.fullmatch(r'GSE\d+', g):
                logging.error('非法 GSE ID，跳过: %s', g)
                continue
            if g not in ids:
                ids.append(g)
        return ids
    with Path(args.ids_file).open(encoding='utf-8-sig') as f:
        ids, seen = [], set()
        for line in f:
            g = line.split('#', 1)[0].strip().upper()
            if re.fullmatch(r'GSE\d+', g) and g not in seen:
                seen.add(g)
                ids.append(g)
    return ids


def configure_logging():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f'geo_step2_{datetime.now():%Y%m%d_%H%M%S}.log'
    fmt = logging.Formatter('%(asctime)s [%(levelname)s] %(message)s',
                            datefmt='%Y-%m-%d %H:%M:%S')
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)
        h.close()
    for handler in (logging.StreamHandler(), logging.FileHandler(log_file, encoding='utf-8')):
        handler.setFormatter(fmt)
        root.addHandler(handler)
    return log_file


def main():
    parser = argparse.ArgumentParser(description='GEO 衰老分析 Step2（多数据集版）')
    parser.add_argument('--gse', action='append', metavar='GSE',
                        help='只处理指定 GSE（可重复）；缺省时读 --ids-file')
    parser.add_argument('--ids-file', default=str(IDS_FILE),
                        help=f'GSE 清单文件（默认 {IDS_FILE}）')
    parser.add_argument('--list', action='store_true', help='仅列出数据集清单')
    args = parser.parse_args()

    log_file = configure_logging()
    logging.info('项目根目录: %s', PROJECT_ROOT)
    logging.info('日志文件: %s', log_file)
    if GEOparse is None:
        logging.error('缺少依赖 GEOparse，无法继续')
        return 2
    if multipletests is None:
        logging.warning('statsmodels 不可用，FDR 使用内置 BH 实现')

    ids = read_ids(args)
    if args.list:
        for g in ids:
            mode = 'suppl' if g in SUPPL_DATASETS else 'soft'
            print(f'{g}  mode={mode}')
        return 0
    if not ids:
        logging.error('清单为空: %s', args.ids_file)
        return 2

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    for gse_id in ids:
        logging.info('=' * 70)
        logging.info('%s 开始分析', gse_id)
        rec = {'gse_id': gse_id, 'status': '', 'reason': ''}
        try:
            rec = process_dataset(gse_id)
            logging.info('%s 完成: %d 组, %d 基因, %d 显著(FDR<0.05)',
                         gse_id, rec['n_groups'], rec['n_genes'], rec['n_sig'])
        except FileNotFoundError as exc:
            rec.update(status='missing_data', reason=str(exc))
            logging.warning('%s 数据缺失: %s', gse_id, exc)
        except Exception as exc:
            rec.update(status='failed', reason=f'{type(exc).__name__}: {exc}')
            logging.exception('%s 分析失败', gse_id)
        records.append(rec)
        pd.DataFrame(records).to_csv(RESULT_DIR / 'geo_step2_manifest.csv', index=False)

    logging.info('=' * 70)
    counts = pd.Series([r['status'] for r in records]).value_counts().to_dict()
    logging.info('汇总: %s', counts)
    logging.info('结果目录: %s', RESULT_DIR)
    return 1 if counts.get('failed') or counts.get('missing_data') else 0


if __name__ == '__main__':
    sys.exit(main())
