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

# UniProt "by XXX" 注名中的泛称/旧名 → 图节点名（键值均大写后匹配）
KINASE_ALIASES = {
    'PKA': ['PRKACA', 'PRKACB', 'PRKACG'],
    'PKC-ALPHA': ['PRKCA'], 'PKC-BETA': ['PRKCB'], 'PKC-GAMMA': ['PRKCG'],
    'PKC': ['PRKCA', 'PRKCB', 'PRKCG', 'PRKCQ', 'PRKCD', 'PRKCE', 'PRKCI', 'PRKCH', 'PRKCL', 'PRKCZ', 'PRKCQ'],
    'CK2': ['CSNK2A1', 'CSNK2A2'],
    'CKII': ['CSNK2A1', 'CSNK2A2'],
    'AMPK': ['PRKAA1', 'PRKAA2'],
    'AMPK-ALPHA': ['PRKAA1', 'PRKAA2'],
    'GSK3-BETA': ['GSK3B'], 'GSK3B': ['GSK3B'],
    'GSK-3': ['GSK3A', 'GSK3B'],
    'PKB': ['AKT1', 'AKT2', 'AKT3'], 'PKB/AKT1': ['AKT1'], 'AKT': ['AKT1', 'AKT2', 'AKT3'],
    'ERK': ['MAPK1', 'MAPK3'], 'ERK1': ['MAPK3'], 'ERK2': ['MAPK1'],
    'RSK': ['RPS6KA1', 'RPS6KA2', 'RPS6KA3', 'RPS6KA4', 'RPS6KA5', 'RPS6KA6'],
    'P38': ['MAPK11', 'MAPK12', 'MAPK13', 'MAPK14'],
    'JNK': ['MAPK8', 'MAPK9', 'MAPK10'],
    'CDK': ['CDK1', 'CDK2', 'CDK4', 'CDK5', 'CDK6', 'CDK7', 'CDK9'],
    'MAPKAPK2': ['MAPKAPK2'], 'MAPKAP': ['MAPKAPK2', 'MAPKAPK3', 'MAPKAPK5'],
    'CHK1': ['CHEK1'], 'CHK2': ['CHEK2'],
    'ROCK': ['ROCK1', 'ROCK2'],
    'BRSK': ['BRSK1', 'BRSK2'],
    'MLK': ['MAP3K9', 'MAP3K10', 'MAP3K11'],
    'IKK': ['CHUK', 'IKBKB', 'IKBKG'],
    'PDK1': ['PDPK1'],
    'SMG1': ['SMG1'], 'ATM': ['ATM'], 'ATR': ['ATR'], 'DNA-PK': ['PRKDC'], 'DNAPK': ['PRKDC'],
    'SRC': ['SRC'], 'ABL': ['ABL1', 'ABL2'], 'FYN': ['FYN'], 'LYN': ['LYN'], 'LCK': ['LCK'],
    'BARK': ['GRK2', 'GRK5'], 'GRK': ['GRK1', 'GRK2', 'GRK3', 'GRK4', 'GRK5', 'GRK6', 'GRK7'],
    'CAMK2': ['CAMK2A', 'CAMK2B', 'CAMK2D', 'CAMK2G'], 'CAMK': ['CAMK1', 'CAMK2A', 'CAMK2B', 'CAMK2D', 'CAMK2G', 'CAMK4'],
    'NEK': ['NEK1', 'NEK2', 'NEK3', 'NEK4', 'NEK6', 'NEK7', 'NEK9', 'NEK10', 'NEK11'],
    'PLK': ['PLK1', 'PLK2', 'PLK3', 'PLK4'], 'POLO': ['PLK1'],
    'STE20': ['MAP4K1', 'MAP4K2', 'MAP4K3', 'MAP4K4', 'MAP4K5', 'MAP4K6'],
    'PAK': ['PAK1', 'PAK2', 'PAK3', 'PAK4', 'PAK5', 'PAK6'],
    'MEK': ['MAP2K1', 'MAP2K2'], 'MEKK': ['MAP3K1', 'MAP3K2', 'MAP3K3', 'MAP3K4'],
    'MKK': ['MAP2K3', 'MAP2K4', 'MAP2K6', 'MAP2K7'],
    'VEGFR': ['KDR', 'FLT1', 'FLT4'], 'EGFR': ['EGFR'], 'FGFR': ['FGFR1', 'FGFR2', 'FGFR3', 'FGFR4'],
    'INSULIN-RECEPTOR': ['INSR', 'INSRR'], 'PDGFR': ['PDGFRA', 'PDGFRB'], 'MET': ['MET'],
    'TTBK': ['TTBK1', 'TTBK2'], 'MARK': ['MARK1', 'MARK2', 'MARK3', 'MARK4'],
    'SIK': ['SIK1', 'SIK2', 'SIK3'], 'NUAK': ['NUAK1', 'NUAK2'],
    'MST': ['STK3', 'STK4'], 'MST1': ['STK3'], 'MST2': ['STK4'],
    'LATS': ['LATS1', 'LATS2'], 'TAO': ['TAOK1', 'TAOK2', 'TAOK3'],
    'DAP': ['DAPK1', 'DAPK2', 'DAPK3'], 'DAPK': ['DAPK1', 'DAPK2', 'DAPK3'],
    'IRAK': ['IRAK1', 'IRAK2', 'IRAK3', 'IRAK4'],
    'RIPK': ['RIPK1', 'RIPK2', 'RIPK3', 'RIPK4'],
    'TTK': ['TTK'], 'NEK2': ['NEK2'], 'SRPK': ['SRPK1', 'SRPK2', 'SRPK3'],
    'DYRK': ['DYRK1A', 'DYRK1B', 'DYRK2', 'DYRK3', 'DYRK4'],
    'MAPK': ['MAPK1', 'MAPK3', 'MAPK8', 'MAPK9', 'MAPK10', 'MAPK11', 'MAPK12', 'MAPK13', 'MAPK14'],
    'TRIM': ['TRIM28'], 'FAK': ['PTK2'], 'PYK2': ['PTK2B'], 'JAK': ['JAK1', 'JAK2', 'JAK3', 'TYK2'],
    'SYK': ['SYK'], 'TEC': ['TEC', 'BMX', 'BTK', 'ITK', 'TXK'], 'FGR': ['FGR'],
    'AURK': ['AURKA', 'AURKB', 'AURKC'], 'AURORA': ['AURKA', 'AURKB', 'AURKC'],
    'VPS34': ['PIK3C3'], 'PI3K': ['PIK3CA', 'PIK3CB', 'PIK3CD', 'PIK3CG'], 'PI4K': ['PI4KA', 'PI4KB'],
    'CK1': ['CSNK1A1', 'CSNK1A2', 'CSNK1B', 'CSNK1D', 'CSNK1E', 'CSNK1G1', 'CSNK1G2', 'CSNK1G3'],
}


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
            for node in KINASE_ALIASES.get(kin, [kin]):
                kinase_sites.add((node, uniprot, pos))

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
    sub = predictions.loc[has_pair, ['UniProt', 'Position', 'AA', 'Kinase_norm']]
    predictions['AllDB_site'] = False
    predictions['AllDB_kinase_site'] = False
    site_keys = pd.MultiIndex.from_arrays(
        [sub['UniProt'], sub['Position'].astype(int)])
    predictions.loc[has_pair, 'AllDB_site'] = (
        site_keys.isin({(u, p) for u, p, a in sites if a == ''}))
    pair_keys = pd.MultiIndex.from_arrays(
        [sub['Kinase_norm'], sub['UniProt'], sub['Position'].astype(int)])
    predictions.loc[has_pair, 'AllDB_kinase_site'] = pair_keys.isin(kinase_sites)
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
