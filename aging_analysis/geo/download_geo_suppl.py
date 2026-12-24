#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""下载 GEO 系列级补充表达矩阵到 data/{GSE}_suppl/，已存在则跳过。

用法：
  python aging_analysis/geo/download_geo_suppl.py            # 下载全部清单
  python aging_analysis/geo/download_geo_suppl.py --gse GSE61260
"""
import argparse
from datetime import datetime
import logging
import sys
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / 'aging_analysis/geo/data'
LOG_DIR = PROJECT_ROOT / 'aging_analysis/geo/logs'

SUPPL_FILES = {
    'GSE164471': 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE164nnn/GSE164471/suppl/GSE164471_GESTALT_Muscle_ENSG_counts_annotated.csv.gz',
    'GSE193141': 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE193nnn/GSE193141/suppl/GSE193141_rna_counts_011622.csv.gz',
    'GSE182338': 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE182nnn/GSE182338/suppl/GSE182338_LEP_MEP_raw_counts_matrix.csv.gz',
    'GSE61260': 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE61nnn/GSE61260/suppl/GSE61260_datLiverNormalizedExpr.csv.gz',
    'GSE141255': 'https://ftp.ncbi.nlm.nih.gov/geo/series/GSE141nnn/GSE141255/suppl/GSE141255_normalized_data.txt.gz',
}


def main():
    parser = argparse.ArgumentParser(description='下载 GEO 系列级补充表达矩阵')
    parser.add_argument('--gse', action='append', metavar='GSE_ID',
                        help='只下载指定 GSE（可重复）；缺省为全部清单')
    args = parser.parse_args()

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f'geo_suppl_download_{datetime.now():%Y%m%d_%H%M%S}.log'
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[logging.StreamHandler(), logging.FileHandler(log_file, encoding='utf-8')],
    )
    logging.info('日志文件: %s', log_file)

    targets = {g: u for g, u in SUPPL_FILES.items()
               if not args.gse or g in args.gse}
    n_ok = n_skip = n_fail = 0
    for gse_id, url in targets.items():
        dest = DATA_DIR / f'{gse_id}_suppl' / url.rsplit('/', 1)[-1]
        if dest.exists():
            logging.info('%s 已存在，跳过: %s (%d bytes)', gse_id, dest.name, dest.stat().st_size)
            n_skip += 1
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + '.tmp')
        try:
            logging.info('%s 开始下载: %s', gse_id, url)
            with urllib.request.urlopen(url, timeout=120) as resp, \
                    open(tmp, 'wb') as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            tmp.replace(dest)
            logging.info('%s 完成: %s (%d bytes)', gse_id, dest.name, dest.stat().st_size)
            n_ok += 1
        except Exception as exc:
            logging.exception('%s 下载失败: %s', gse_id, exc)
            if tmp.exists():
                tmp.unlink()
            n_fail += 1
    logging.info('下载汇总: 成功=%d, 跳过=%d, 失败=%d', n_ok, n_skip, n_fail)
    return 1 if n_fail else 0


if __name__ == '__main__':
    sys.exit(main())
