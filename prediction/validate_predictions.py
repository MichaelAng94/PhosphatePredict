#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
预测结果交叉验证：用 UniProt 独立注释验证预测位点。

匹配逻辑: 预测的 EPSD 位点 → mapping_epsd_to_gene.csv 反查 UniProt → 与 UniProt
磷酸化注释比对（位点级 + 激酶-位点级）。
输出: prediction/validated_predictions.csv、verified_high_confidence.csv、
      verified_kinase_site.csv、novel_high_confidence.csv
"""
import logging
import os
import re

import pandas as pd

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PREDICTION_FILE = os.path.join(BASE_DIR, 'kinase_substrate_predictions.csv')
OUTPUT_FILE = os.path.join(BASE_DIR, 'validated_predictions.csv')
VALIDATION_FILE = os.path.join(BASE_DIR, 'uniprot_phosphorylation.tsv')
MAPPING_FILE = os.path.join(os.path.dirname(BASE_DIR), 'origin_data', 'mapping_epsd_to_gene.csv')


def load_epsd_to_uniprot():
    mp = pd.read_csv(MAPPING_FILE, dtype=str)
    epsd_to_uniprot = dict(zip(mp['epsd_id'].str.strip(),
                               mp['uniprot_id'].str.strip().str.upper()))
    logging.info("EPSD → UniProt 映射: %d 条", len(epsd_to_uniprot))
    return epsd_to_uniprot


def load_uniprot_validation():
    logging.info("加载 UniProt 验证数据: %s", VALIDATION_FILE)
    if not os.path.exists(VALIDATION_FILE):
        logging.error("文件不存在: %s", VALIDATION_FILE)
        return set(), set()

    df = pd.read_csv(VALIDATION_FILE, sep='\t', dtype=str)
    sites = set()
    kinase_sites = set()
    for _, row in df.iterrows():
        uniprot = str(row['UniProt']).strip().upper()
        pos_str = re.sub(r'[^0-9]', '', str(row['Position']))
        pos = int(pos_str) if pos_str else -1
        if pos <= 0 or not uniprot:
            continue
        aa = str(row.get('AA', '')).strip()
        if aa not in ('S', 'T', 'Y'):
            aa = ''
        sites.add((uniprot, pos, aa))
        sites.add((uniprot, pos, ''))
        kin = str(row.get('Kinase', '')).strip().upper()
        if kin:
            kinase_sites.add((kin, uniprot, pos))

    logging.info("位点: %d, 激酶-位点对: %d", len(sites), len(kinase_sites))
    return sites, kinase_sites


def load_predictions():
    logging.info("加载预测结果: %s", PREDICTION_FILE)
    df = pd.read_csv(PREDICTION_FILE)
    parsed = df['site'].astype(str).str.extract(r'^(EP\d+)_([STY])(\d+)$')
    df['EPSD_ID'] = parsed[0].fillna('')
    df['AA'] = parsed[1].fillna('')
    df['Position'] = pd.to_numeric(parsed[2], errors='coerce').fillna(-1).astype(int)
    df['Kinase_norm'] = df['kinase'].astype(str).str.strip().str.upper()
    logging.info("总预测: %d 条", len(df))
    return df


def validate(predictions, epsd_to_uniprot, sites, kinase_sites):
    predictions['UniProt'] = predictions['EPSD_ID'].map(
        lambda e: epsd_to_uniprot.get(e, '')).fillna('')
    has_uniprot = int(predictions['UniProt'].ne('').sum())
    logging.info("有 UniProt 映射: %d / %d", has_uniprot, len(predictions))

    if not sites:
        predictions['AllDB_site'] = False
        predictions['AllDB_kinase_site'] = False
        return predictions

    has_pair = predictions['UniProt'].ne('') & predictions['Position'].gt(0)
    preds_sub = predictions[has_pair]
    site_hit = pd.Series(False, index=predictions.index)
    kinase_site_hit = pd.Series(False, index=predictions.index)
    for idx, row in preds_sub.iterrows():
        uniprot = row['UniProt']
        pos = row['Position']
        site_hit[idx] = (uniprot, pos, row['AA']) in sites or (uniprot, pos, '') in sites
        if row['Kinase_norm'] and kinase_sites:
            kinase_site_hit[idx] = (row['Kinase_norm'], uniprot, pos) in kinase_sites
    predictions['AllDB_site'] = site_hit
    predictions['AllDB_kinase_site'] = kinase_site_hit
    return predictions


def report(predictions):
    n = len(predictions)
    sv = int(predictions['AllDB_site'].sum())
    kv = int(predictions['AllDB_kinase_site'].sum())
    print(f"\n总预测: {n} 条")
    print(f"位点验证 (位点在 UniProt 中已知): {sv} ({100 * sv / n:.1f}%)")
    print(f"激酶-位点验证 (激酶+位点均已知): {kv} ({100 * kv / n:.1f}%)")

    print("\n按概率区间统计:")
    bins = [(0.7, 0.8), (0.8, 0.9), (0.9, 0.95), (0.95, 0.99), (0.99, 1.01)]
    for lo, hi in bins:
        mask = (predictions['probability'] >= lo) & (predictions['probability'] < hi)
        subset = predictions[mask]
        if len(subset) == 0:
            continue
        s = int(subset['AllDB_site'].sum())
        k = int(subset['AllDB_kinase_site'].sum())
        print(f"  [{lo:.2f}, {hi:.2f}): {len(subset):>8d} 条 | "
              f"位点={s}({100 * s / len(subset):.1f}%) | 激酶-位点={k}({100 * k / len(subset):.1f}%)")

    novel = predictions[(predictions['probability'] >= 0.9) & (~predictions['AllDB_site'])]
    novel = novel.sort_values('probability', ascending=False)
    if len(novel) > 0:
        novel.to_csv(os.path.join(BASE_DIR, 'novel_high_confidence.csv'), index=False)
        print(f"\n高概率新发现 (>=0.9, UniProt 无记录): {len(novel)} 条 → novel_high_confidence.csv")

    verified = predictions[predictions['AllDB_site'] & (predictions['probability'] >= 0.9)]
    verified = verified.sort_values('probability', ascending=False)
    if len(verified) > 0:
        verified.to_csv(os.path.join(BASE_DIR, 'verified_high_confidence.csv'), index=False)
        print(f"\n位点验证成功高概率预测 (>=0.9): {len(verified)} 条 → verified_high_confidence.csv")
        print(verified.head(20)[['kinase', 'site', 'probability', 'UniProt']].to_string(index=False))

    kin_verified = predictions[predictions['AllDB_kinase_site']]
    kin_verified = kin_verified.sort_values('probability', ascending=False)
    if len(kin_verified) > 0:
        kin_verified.to_csv(os.path.join(BASE_DIR, 'verified_kinase_site.csv'), index=False)
        print(f"\n激酶-位点均验证成功: {len(kin_verified)} 条 → verified_kinase_site.csv")
        print(kin_verified.head(20)[['kinase', 'site', 'probability', 'UniProt']].to_string(index=False))


def main():
    epsd_to_uniprot = load_epsd_to_uniprot()
    sites, kinase_sites = load_uniprot_validation()
    if not sites:
        print("没有验证数据，请先运行: python3 prediction/download_uniprot_phospho.py")
        return
    predictions = load_predictions()
    predictions = validate(predictions, epsd_to_uniprot, sites, kinase_sites)
    predictions.to_csv(OUTPUT_FILE, index=False)
    print(f"已保存: {OUTPUT_FILE}")
    report(predictions)


if __name__ == '__main__':
    main()
