#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P1 位点清单：合并人类实验观测位点与外部候选集，统一物理位点键并校验残基。

物理位点键 = UniProt accession + position + residue；同一物理位点只保留一行，
EPSD 仅作为旧图节点的对应标识，不另建节点。中心残基用 Total.fasta 的实际序列核对，
不一致或缺序列的记录单列，不静默修正。

来源：EPSD 汇总与 PSP（B）、本地 UniProt MOD_RES（C）、KinoPlex 可磷酸化 ST（D）、AFK 位点表（D）
输出：origin_data/expanded/site_universe.csv.gz     候选清单与纳入状态
      origin_data/expanded/site_universe_summary.json 规模、STY 分布、纳入/排除原因
用法（WSL 项目根目录）：python3 data_prep/expand_site_universe.py
"""

import json
import logging
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / 'data_prep'))

LOG_PATH = PROJECT_ROOT / f"logs/expand_site_universe_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler(LOG_PATH, mode='a', encoding='utf-8'), logging.StreamHandler()],
)
log = logging.getLogger(__name__)

TOTAL_FASTA = PROJECT_ROOT / 'origin_data/Total.fasta'
EPSD_PAIRS = PROJECT_ROOT / 'origin_data/kinase_substrate_pairs_detailed.csv'
PSP_PATH = PROJECT_ROOT / 'origin_data/PhosphoSitePlus.txt'
UNIPROT_PATH = PROJECT_ROOT / 'prediction/uniprot_phosphorylation.tsv'
KINOPLEX_ST = PROJECT_ROOT / 'origin_data/kinoplex/phosphocompetent_ST.csv'
AFK_MAP = PROJECT_ROOT / 'origin_data/afk_site_map.csv'
GRAPH_PATH = PROJECT_ROOT / 'origin_data/joint_hetero_graph_motif.pt'
FEATURE_DIR = PROJECT_ROOT / 'origin_data/substate/protein_out'
OUT_DIR = PROJECT_ROOT / 'origin_data/expanded'

UNIVERSE = {}


def add(acc, pos, res, source, kinase=''):
    acc = str(acc).strip().upper()
    res = str(res).strip().upper()
    if not acc or not res or res not in ('S', 'T', 'Y'):
        return
    try:
        pos = int(pos)
    except (TypeError, ValueError):
        return
    if pos <= 0:
        return
    rec = UNIVERSE.setdefault((acc, pos, res), {'sources': set(), 'kinases': set()})
    rec['sources'].add(source)
    if isinstance(kinase, str) and kinase.strip():
        rec['kinases'].add(kinase.strip())


def read_epsd_pairs():
    for path, src in ((EPSD_PAIRS, 'EPSD'), (PSP_PATH, 'PSP')):
        df = pd.read_csv(path, sep='\t' if path == PSP_PATH else ',', dtype=str)
        df.columns = [c.strip() for c in df.columns]
        for acc, token, kin, s in zip(df['UniProt'], df['Position'], df['Kinase'], df['Source']):
            token = str(token).strip()
            if len(token) < 2:
                continue
            add(acc, token[1:], token[0], f"{src}:{s}", kin)
        log.info(f"{src}: {len(df):,} 行")


def read_uniprot_modres():
    df = pd.read_csv(UNIPROT_PATH, sep='\t', dtype=str)
    for acc, pos, aa, kin in zip(df['UniProt'], df['Position'], df['AA'], df['Kinase']):
        add(acc, pos, aa, 'UniProt:MOD_RES', kin)
    log.info(f"UniProt MOD_RES: {len(df):,} 行")


def read_kinoplex():
    df = pd.read_csv(KINOPLEX_ST, dtype=str)
    log.info(f"KinoPlex ST: {len(df):,} 行（残基待序列核对）")
    return df['site'].astype(str).str.strip()


def read_afk():
    df = pd.read_csv(AFK_MAP, dtype=str)
    for acc, pos, res in zip(df['substrate_accession'], df['unp_residue_number'], df['unp_residue_name']):
        add(acc, pos, res, 'AFK')
    log.info(f"AFK: {len(df):,} 行")


def load_sequences(needed: set) -> tuple:
    """返回 (accession -> 序列, accession -> [(EPSD, gene), …])，只保留需要的 accession。"""
    seqs, epsd_of = {}, {}
    acc = None
    buf = []
    with open(TOTAL_FASTA) as f:
        for line in f:
            if line.startswith('>'):
                if acc is not None and acc in needed:
                    seqs[acc] = ''.join(buf).upper()
                head = line[1:].split()[0].split('|')
                acc = head[1].upper() if len(head) >= 2 else None
                epsd = head[0] if head else ''
                gene = head[2] if len(head) >= 3 else ''
                if acc:
                    if acc in needed:
                        epsd_of.setdefault(acc, []).append((epsd, gene))
                buf = []
            else:
                buf.append(line.strip())
    if acc is not None and acc in needed:
        seqs[acc] = ''.join(buf).upper()
    log.info(f"Total.fasta 载入 {len(seqs):,}/{len(needed):,} 个待用蛋白序列")
    return seqs, epsd_of


def existing_feature_names() -> set:
    return {p.name for p in FEATURE_DIR.iterdir() if p.suffix == '.npy'}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    read_epsd_pairs()
    read_uniprot_modres()
    read_afk()
    kinoplex = read_kinoplex()

    needed = {k[0] for k in UNIVERSE} | {s.rsplit('_', 1)[0].upper() for s in kinoplex}
    seqs, epsd_of = load_sequences(needed)

    for site in kinoplex:
        acc, pos = site.rsplit('_', 1)
        seq = seqs.get(acc.upper())
        if not seq or not pos.isdigit() or int(pos) > len(seq):
            continue
        add(acc, pos, seq[int(pos) - 1], 'KinoPlex:phosphocompetent_ST')
    log.info(f"合并后物理位点 {len(UNIVERSE):,}")

    old_sites = set(torch.load(GRAPH_PATH, map_location='cpu', weights_only=False)['site'].node_names)
    log.info(f"旧图位点 {len(old_sites):,}")

    feat_names = existing_feature_names()
    rows = []
    for (acc, pos, res), rec in UNIVERSE.items():
        seq = seqs.get(acc)
        if seq is None:
            status, reason = 'excluded', 'no_sequence'
        elif pos > len(seq):
            status, reason = 'excluded', 'position_out_of_range'
        elif seq[pos - 1] != res:
            status, reason = 'review', 'residue_mismatch'
        else:
            status, reason = 'accepted', ''

        candidates = epsd_of.get(acc, [])
        epsd, gene = '', ''
        for cand_epsd, cand_gene in candidates:
            if f"{cand_epsd}_{res}{pos}" in old_sites:
                epsd, gene = cand_epsd, cand_gene
                break
        if not epsd and candidates:
            epsd, gene = candidates[0]

        site_key = f"{epsd or acc}_{res}{pos}"
        rows.append({
            'uniprot': acc,
            'position': pos,
            'residue': res,
            'epsd_id': epsd,
            'substrate_gene': gene,
            'site_key': site_key,
            'in_old_graph': any(f"{e}_{res}{pos}" in old_sites for e, _ in candidates),
            'sequence_verified': status == 'accepted',
            'status': status,
            'exclusion_reason': reason,
            'sources': ';'.join(sorted(rec['sources'])),
            'n_kinase_labels': len(rec['kinases']),
            'has_kinase_label': bool(rec['kinases']),
            'has_kinoplex': any(s.startswith('KinoPlex') for s in rec['sources']),
            'has_afk': 'AFK' in rec['sources'],
            'has_protein_feature': any(f"{e}|{acc}|{g}.npy" in feat_names for e, g in candidates) if candidates else False,
        })

    df = pd.DataFrame(rows)
    df = df.sort_values(['status', 'uniprot', 'position'])
    out_path = OUT_DIR / 'site_universe.csv.gz'
    df.to_csv(out_path, index=False, compression='gzip')

    acc_df = df[df['status'] == 'accepted']
    summary = {
        'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'n_candidates': int(len(df)),
        'n_accepted': int(len(acc_df)),
        'n_review': int((df['status'] == 'review').sum()),
        'status_counts': df['status'].value_counts().to_dict(),
        'exclusion_reason_counts': df['exclusion_reason'].replace('', 'accepted').value_counts().to_dict(),
        'residue_counts_all': df['residue'].value_counts().to_dict(),
        'residue_counts_accepted': acc_df['residue'].value_counts().to_dict(),
        'n_in_old_graph': int(acc_df['in_old_graph'].sum()),
        'n_new_sites': int((~acc_df['in_old_graph']).sum()),
        'n_with_kinase_label': int(acc_df['has_kinase_label'].sum()),
        'n_kinoplex': int(acc_df['has_kinoplex'].sum()),
        'n_afk': int(acc_df['has_afk'].sum()),
        'n_with_protein_feature': int(acc_df['has_protein_feature'].sum()),
        'source_hits': {s: int(acc_df['sources'].str.contains(s, regex=False).sum())
                        for s in ['PSP', 'EPSD', 'UniProt', 'KinoPlex', 'AFK']},
        'n_proteins': int(acc_df['uniprot'].nunique()),
    }
    (OUT_DIR / 'site_universe_summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                        encoding='utf-8')
    log.info(f"候选 {len(df):,}；纳入 {len(acc_df):,}；待核对 {(df['status'] == 'review').sum():,}；"
             f"新位点 {(~acc_df['in_old_graph']).sum():,}")
    log.info(f"输出 {out_path}")


if __name__ == '__main__':
    main()
