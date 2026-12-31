#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
P1 位点窗口：为 site_universe 中纳入的位点生成 31 aa 序列窗口并校验中心残基。

窗口约定与训练一致：中心 −15/+15，越界处补 '-'（编码为 0），中心残基必须等于记录残基。
表头写成 >{site_key}|{残基}{位置}|window_15，可被 data_prep/add_motif_features.py 直接解析。
输出：origin_data/expanded/site_windows.fasta、site_windows_report.json
用法（WSL 项目根目录）：python3 data_prep/build_site_windows.py [--include-old]
"""

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOG_PATH = PROJECT_ROOT / f"logs/build_site_windows_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.FileHandler(LOG_PATH, mode='a', encoding='utf-8'), logging.StreamHandler()],
)
log = logging.getLogger(__name__)

UNIVERSE = PROJECT_ROOT / 'origin_data/expanded/site_universe.csv.gz'
TOTAL_FASTA = PROJECT_ROOT / 'origin_data/Total.fasta'
OUT = PROJECT_ROOT / 'origin_data/expanded/site_windows.fasta'
FLANK = 15


def load_sequences(needed: set) -> dict:
    seqs, acc, buf = {}, None, []
    with open(TOTAL_FASTA) as f:
        for line in f:
            if line.startswith('>'):
                if acc in needed and buf:
                    seqs[acc] = ''.join(buf).upper()
                head = line[1:].split()[0].split('|')
                acc = head[1].upper() if len(head) >= 2 else None
                buf = []
            else:
                buf.append(line.strip())
    if acc in needed and buf:
        seqs[acc] = ''.join(buf).upper()
    return seqs


def window(seq: str, pos: int) -> tuple:
    """1-based 位点取 ±FLANK 窗口，越界补 '-'；返回 (窗口串, 是否补过)。"""
    idx = pos - 1
    left = seq[max(0, idx - FLANK):idx]
    right = seq[idx + 1:idx + 1 + FLANK]
    padded = left.rjust(FLANK, '-') + seq[idx] + right.ljust(FLANK, '-')
    return padded, len(left) < FLANK or len(right) < FLANK


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--include-old', action='store_true', help='同时输出旧图位点窗口，用于 P3 回放')
    args = ap.parse_args()

    uni = pd.read_csv(UNIVERSE, dtype={'residue': str})
    uni = uni[uni['status'] == 'accepted']
    if not args.include_old:
        uni = uni[~uni['in_old_graph']]
    log.info(f"待生成窗口位点 {len(uni):,}")

    seqs = load_sequences(set(uni['uniprot']))
    log.info(f"载入序列 {len(seqs):,}")

    n, n_pad, n_bad, n_noseq = 0, 0, 0, 0
    with open(OUT, 'w') as f:
        for acc, pos, res, key in zip(uni['uniprot'], uni['position'], uni['residue'], uni['site_key']):
            seq = seqs.get(acc)
            if not seq or pos > len(seq):
                n_noseq += 1
                continue
            if seq[pos - 1] != res:
                n_bad += 1
                continue
            w, padded = window(seq, pos)
            if len(w) != 2 * FLANK + 1 or w[FLANK] != res:
                n_bad += 1
                continue
            n_pad += bool(padded)
            acc_key = key.rsplit('_', 1)[0]
            f.write(f">{acc_key}|{res}{pos}|window_{FLANK}\n{w}\n")
            n += 1

    report = {
        'generated_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'flank': FLANK,
        'n_written': n,
        'n_padded': n_pad,
        'n_center_mismatch': n_bad,
        'n_no_sequence': n_noseq,
        'include_old': args.include_old,
        'output': str(OUT),
    }
    (OUT.parent / 'site_windows_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                          encoding='utf-8')
    log.info(f"写入 {n:,} 条窗口（补齐 {n_pad:,}，中心不符 {n_bad}，缺序列 {n_noseq}）-> {OUT}")


if __name__ == '__main__':
    main()
