#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
按来源把现有位点清单重新分层，不重新下载、不改动原始清单。

A 核心：已在旧图中的位点（现有预测覆盖）
B 扩展节点：UniProt MOD_RES / PSP / EPSD 实验观测位点
C 结构候选：仅来自 KinoPlex 结构可磷酸化预测

层级取优先级 A > B > C；B 与 C 的重叠单独统计。未纳入/待复核记录保留原状态，不分配层级。
输出：origin_data/expanded/site_tiers.csv.gz、site_tiers_summary.json
用法（WSL 项目根目录）：python3 data_prep/stratify_sites.py
"""

import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
UNIVERSE = PROJECT_ROOT / 'origin_data/expanded/site_universe.csv.gz'
SUMMARY_IN = PROJECT_ROOT / 'origin_data/expanded/site_universe_summary.json'
OUT_DIR = PROJECT_ROOT / 'origin_data/expanded'

LOG_PATH = PROJECT_ROOT / f"logs/stratify_sites_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler(LOG_PATH, mode='a', encoding='utf-8'), logging.StreamHandler()],
)
log = logging.getLogger(__name__)

OBSERVATION_PREFIX = ('UniProt:', 'PSP:', 'EPSD:')


def source_flags(sources: str) -> dict:
    parts = [p.strip() for p in str(sources or '').split(';') if p.strip()]
    return {
        'has_uniprot_modres': any(p.startswith('UniProt:') for p in parts),
        'has_psp': any(p.startswith('PSP:') for p in parts),
        'has_epsd': any(p.startswith('EPSD:') for p in parts),
        'has_kinoplex': any(p.startswith('KinoPlex:') for p in parts),
        'has_afk': 'AFK' in parts,
    }


def main() -> None:
    uni = pd.read_csv(UNIVERSE, dtype={'residue': str, 'epsd_id': str, 'site_key': str,
                                       'uniprot': str, 'position': str, 'sources': str,
                                       'substrate_gene': str, 'status': str}, low_memory=False)
    flags = pd.DataFrame([source_flags(s) for s in uni['sources']])
    uni = uni.drop(columns=[c for c in ('has_kinoplex', 'has_afk') if c in uni.columns])
    uni = pd.concat([uni, flags], axis=1)
    uni['is_observation'] = uni[['has_uniprot_modres', 'has_psp', 'has_epsd']].any(axis=1)
    uni['is_kinoplex_only'] = uni['has_kinoplex'] & ~uni['is_observation']

    accepted = uni['status'].eq('accepted')
    in_old = uni['in_old_graph'].astype(str).str.lower().eq('true')

    tier = pd.Series('', index=uni.index, dtype=object)
    tier[accepted & in_old] = 'A'
    tier[accepted & ~in_old & uni['is_observation']] = 'B'
    tier[accepted & ~in_old & uni['is_kinoplex_only']] = 'C'
    public = uni['status'].where(~accepted, tier)
    uni['tier'] = public

    keep_cols = ['site_key', 'uniprot', 'position', 'residue', 'epsd_id', 'substrate_gene',
                 'in_old_graph', 'sequence_verified', 'status', 'exclusion_reason', 'sources',
                 'has_uniprot_modres', 'has_psp', 'has_epsd', 'has_kinoplex', 'has_afk',
                 'is_observation', 'is_kinoplex_only', 'n_kinase_labels', 'has_kinase_label',
                 'has_protein_feature', 'tier']
    uni[keep_cols].to_csv(OUT_DIR / 'site_tiers.csv.gz', index=False, compression='gzip')

    a = uni['tier'].eq('A')
    b = uni['tier'].eq('B')
    c = uni['tier'].eq('C')
    b_any = accepted & uni['is_observation']
    c_any = accepted & uni['has_kinoplex']

    summary = {
        'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'input': str(UNIVERSE),
        'n_records': int(len(uni)),
        'status_counts': uni['status'].value_counts().to_dict(),
        'tier_counts': uni['tier'].value_counts().to_dict(),
        'tier_residue': {t: uni.loc[uni['tier'].eq(t), 'residue'].value_counts().to_dict()
                         for t in ('A', 'B', 'C')},
        'observation_all': int(b_any.sum()),
        'observation_all_residue': uni.loc[b_any, 'residue'].value_counts().to_dict(),
        'observation_in_old_graph': int((b_any & in_old & accepted).sum()),
        'observation_new': int(b.sum()),
        'observation_new_residue': uni.loc[b, 'residue'].value_counts().to_dict(),
        'observation_with_kinoplex': int((b & uni['has_kinoplex']).sum()),
        'observation_without_kinoplex': int((b & ~uni['has_kinoplex']).sum()),
        'observation_without_kinoplex_residue': uni.loc[b & ~uni['has_kinoplex'], 'residue'].value_counts().to_dict(),
        'kinoplex_all': int(c_any.sum()),
        'kinoplex_only': int(c.sum()),
        'kinoplex_only_residue': uni.loc[c, 'residue'].value_counts().to_dict(),
        'afk_all': int(uni['has_afk'].sum()),
        'kinase_labeled_observation_new': int((b & uni['has_kinase_label'].astype(str).str.lower().eq('true')).sum()),
        'proteins': {t: int(uni.loc[uni['tier'].eq(t), 'epsd_id'].nunique()) for t in ('A', 'B', 'C')},
        'proteins_total': int(uni.loc[accepted, 'epsd_id'].nunique()),
        'duplicate_physical_keys': int(accepted.sum() - uni.loc[accepted, ['uniprot', 'position', 'residue']]
                                       .drop_duplicates().shape[0]),
    }
    if SUMMARY_IN.exists():
        summary['upstream_summary'] = json.loads(SUMMARY_IN.read_text(encoding='utf-8'))
    (OUT_DIR / 'site_tiers_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                     encoding='utf-8')

    log.info(f"层级计数 {summary['tier_counts']}；观测位点 {summary['observation_all']:,}"
             f"（新增 {summary['observation_new']:,}），纯结构候选 {summary['kinoplex_only']:,}")
    log.info(f"重复物理位点 {summary['duplicate_physical_keys']}；输出 {OUT_DIR}")


if __name__ == '__main__':
    main()
