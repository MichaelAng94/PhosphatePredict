#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从 UniProt REST API 下载人类磷酸化位点数据（独立验证源）。

数据源: UniProt reviewed human proteome 的 ft_mod_res 注释
输出: prediction/uniprot_human_modres_raw.tsv（原始）
      prediction/uniprot_phosphorylation.tsv（解析后的磷酸化位点）
"""
import logging
import os
import re
import time
import urllib.request

import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_RAW = os.path.join(DATA_DIR, 'uniprot_human_modres_raw.tsv')
OUTPUT_PARSED = os.path.join(DATA_DIR, 'uniprot_phosphorylation.tsv')

BASE_URL = "https://rest.uniprot.org/uniprotkb/stream"
QUERY = "organism_id:9606 AND reviewed:true"


def download_uniprot():
    if os.path.exists(OUTPUT_RAW) and os.path.getsize(OUTPUT_RAW) > 100000:
        logging.info("原始数据已存在: %s (%d KB)", OUTPUT_RAW, os.path.getsize(OUTPUT_RAW) // 1024)
        return OUTPUT_RAW

    url = f"{BASE_URL}?query={QUERY.replace(' ', '+')}&format=tsv&fields=accession,ft_mod_res&size=500"
    logging.info("从 UniProt REST API 下载 reviewed human 修饰残基数据（2-5 分钟）...")

    all_content = b''
    cursor = None
    batch = 0
    while True:
        batch_url = url + (f"&cursor={cursor}" if cursor else '')
        req = urllib.request.Request(batch_url, headers={'User-Agent': 'Python/3.10'})
        with urllib.request.urlopen(req, timeout=300) as response:
            content = response.read()
            link_header = response.headers.get('Link', '')
        m = re.search(r'cursor=([A-Za-z0-9=]+)', link_header)
        cursor = m.group(1) if m else None

        if batch == 0:
            all_content = content
        else:
            all_content += b'\n' + b'\n'.join(content.split(b'\n')[1:])
        batch += 1
        logging.info("批次 %d: %d bytes, cursor=%s", batch, len(content),
                     cursor[:20] if cursor else 'None')
        if not cursor or len(content) < 100:
            break
        time.sleep(1)

    with open(OUTPUT_RAW, 'wb') as f:
        f.write(all_content)
    logging.info("下载完成: %d KB", len(all_content) // 1024)
    return OUTPUT_RAW


def parse_phosphorylation(raw_file):
    if os.path.exists(OUTPUT_PARSED) and os.path.getsize(OUTPUT_PARSED) > 10000:
        logging.info("解析数据已存在: %s", OUTPUT_PARSED)
        return OUTPUT_PARSED

    records = []
    with open(raw_file, 'r', encoding='utf-8', errors='ignore') as f:
        f.readline()
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 2 or not parts[0].strip() or not parts[1].strip():
                continue
            accession = parts[0].strip()
            for entry in parts[1].split('MOD_RES '):
                entry = entry.strip()
                pos_match = re.match(r'(\d+)', entry)
                note_match = re.search(r'/note="([^"]*)"', entry)
                if not pos_match or not note_match:
                    continue
                note = note_match.group(1)
                if 'phospho' not in note.lower():
                    continue
                low = note.lower()
                if 'phosphothreonine' in low:
                    aa = 'T'
                elif 'phosphotyrosine' in low:
                    aa = 'Y'
                else:
                    aa = 'S'
                kinase_match = re.search(r'(?:by|By)\s+([A-Za-z0-9_/-]+)', note)
                records.append({
                    'UniProt': accession,
                    'Position': int(pos_match.group(1)),
                    'AA': aa,
                    'Note': note[:100],
                    'Kinase': kinase_match.group(1).strip() if kinase_match else '',
                    'Source': 'UniProt',
                })

    df = pd.DataFrame(records)
    df.to_csv(OUTPUT_PARSED, sep='\t', index=False)
    logging.info("蛋白 %d 条注释行，磷酸化位点 %d 个（唯一蛋白 %d），已保存 %s",
                 len(records), len(df), df['UniProt'].nunique(), OUTPUT_PARSED)
    logging.info("S/T/Y 分布: S=%d T=%d Y=%d",
                 (df['AA'] == 'S').sum(), (df['AA'] == 'T').sum(), (df['AA'] == 'Y').sum())
    return OUTPUT_PARSED


def main():
    raw_file = download_uniprot()
    if raw_file:
        parse_phosphorylation(raw_file)
        print(f"原始数据: {raw_file}")
        print(f"解析数据: {OUTPUT_PARSED}")
    else:
        print("下载失败，请检查网络连接")


if __name__ == '__main__':
    main()
