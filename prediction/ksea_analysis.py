#!/usr/bin/env python3
"""
KSEA (Kinase Substrate Enrichment Analysis) Script
检验 Kinase-Diffusion 模型预测的底物位点是否富集于特定激酶的已知靶标集合

Usage:
    pip install pandas scipy statsmodels matplotlib seaborn
    python ksea_analysis.py

Input:
    - Model predictions: predictions/kinase_substrate_predictions.csv
    - Kinase-substrate database: origin_data/kinase_substrate_pairs_detailed.csv

Output:
    - ksea_results/ksea_results.csv: 富集分析结果
    - ksea_results/ksea_kinase_sets.json: 各激酶的底物集合
    - ksea_results/ksea_summary.txt: 文本报告
    - ksea_results/ksea_top20_enrichment.png: 富集分数条形图
    - ksea_results/ksea_volcano.png: 火山图
"""

import os
import json
import re
import warnings
from pathlib import Path

import pandas as pd
import numpy as np
from scipy import stats
from statsmodels.stats.multitest import multipletests


# ========== Configuration ==========
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "origin_data"
PRED_DIR = BASE_DIR / "predictions"
OUTPUT_DIR = BASE_DIR / "ksea_results"

# Model prediction file
PREDICTION_FILE = PRED_DIR / "kinase_substrate_predictions.csv"

# Kinase-substrate database file
KINASE_DB_FILE = DATA_DIR / "kinase_substrate_pairs_detailed.csv"

# Output files
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_FILE = OUTPUT_DIR / "ksea_results.csv"
KINASE_SETS_FILE = OUTPUT_DIR / "kinase_kinase_sets.json"
SUMMARY_FILE = OUTPUT_DIR / "ksea_summary.txt"

# Significance threshold
PVALUE_THRESHOLD = 0.05
FDR_THRESHOLD = 0.10

# Top N predictions to use (None = use all)
TOP_N_PREDICTIONS = None


# ========== Data Loading Functions ==========
def load_model_predictions(filepath):
    """
    加载模型预测结果

    Expected columns: Kinase, Substrate_site, Probability
    Substrate_site format: "EP00XXXXX_S123" or "EP00XXXXX_T123" (EPSD_ID + AA + Position)
    """
    print(f"Loading model predictions from: {filepath}")

    df = pd.read_csv(filepath)
    print(f"  Loaded {len(df)} predictions")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Sample Substrate_site: {df['Substrate_site'].iloc[0]}")

    # 解析 Substrate_site 列，提取 EPSD_ID 和 Position
    df = parse_substrate_site(df)

    # 按概率排序并取 Top N
    df = df.sort_values("Probability", ascending=False)
    if TOP_N_PREDICTIONS is not None:
        df = df.head(TOP_N_PREDICTIONS)
        print(f"  Using top {TOP_N_PREDICTIONS} predictions by probability")

    print(f"  Unique kinases in predictions: {df['Kinase'].nunique()}")
    print(f"  Unique substrates: {df['EPSD_ID'].nunique()}")

    return df


def parse_substrate_site(df):
    """
    解析 Substrate_site 列，提取 EPSD_ID 和 Position

    Substrate_site 格式: "EP00XXXXX_S123" 或 "EP00XXXXX_T123"
    - EPSD_ID: "EP00XXXXX"
    - Position: 123
    """
    substrate_site = df["Substrate_site"].astype(str)

    # 匹配 EPSD_ID 和 Position
    # 格式: EP + 数字 + _ + 氨基酸字母 + 数字
    pattern = r"^(EP\d+)_(S|T|Y)(\d+)$"

    parsed = substrate_site.str.extract(pattern)
    df["EPSD_ID"] = parsed[0]
    df["AA"] = parsed[1]
    df["Position"] = parsed[2].astype(int)

    # 检查解析成功率
    valid_count = df["EPSD_ID"].notna().sum()
    print(f"  Parsed {valid_count}/{len(df)} Substrate_site entries successfully")

    if valid_count < len(df) * 0.9:
        print(f"  WARNING: Low parse rate ({valid_count/len(df)*100:.1f}%)")
        print(f"  Sample unparsed: {df[df['EPSD_ID'].isna()]['Substrate_site'].head(3).tolist()}")

    return df


def load_kinase_database(filepath):
    """
    加载激酶-底物数据库

    Expected columns: EPSD_ID, UniProt, Position, Kinase, Source
    """
    print(f"Loading kinase-substrate database from: {filepath}")

    df = pd.read_csv(filepath)
    print(f"  Loaded {len(df)} known kinase-substrate relationships")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Unique kinases: {df['Kinase'].nunique()}")
    print(f"  Unique substrates: {df['EPSD_ID'].nunique()}")

    # 标准化 Kinase 名称
    df["Kinase"] = df["Kinase"].str.upper().str.strip()

    return df


# ========== ID Mapping Functions ==========
def _extract_numeric_position(position):
    """
    从 Position 列提取纯数字位置
    数据库 Position 可能是 'S298' 或 298，统一提取为纯数字
    """
    pos_str = str(position).strip()
    # 如果以氨基酸字母开头（如 S298, T53, Y123），提取数字部分
    match = re.match(r'^[STY](\d+)$', pos_str, re.IGNORECASE)
    if match:
        return int(match.group(1))
    # 如果已经是纯数字
    try:
        return int(pos_str)
    except ValueError:
        return None


def build_kinase_substrate_mapping(kinase_db):
    """
    构建激酶到已知底物集合的映射

    底物标识符格式: "EPSD_ID_POSITION" (Position 为纯数字)

    Returns:
        dict: {kinase_name: set of substrate identifiers}
    """
    print("Building kinase-substrate mapping...")

    kinase_db = kinase_db.copy()
    kinase_db["Kinase"] = kinase_db["Kinase"].str.upper().str.strip()
    kinase_db["EPSD_ID"] = kinase_db["EPSD_ID"].str.upper().str.strip()

    # 标准化 Position 为纯数字
    kinase_db["Position_num"] = kinase_db["Position"].apply(_extract_numeric_position)
    valid_count = kinase_db["Position_num"].notna().sum()
    print(f"  Parsed Position: {valid_count}/{len(kinase_db)} entries")
    if valid_count < len(kinase_db) * 0.9:
        print(f"  WARNING: Low parse rate for Position column!")
        print(f"  Sample positions: {kinase_db['Position'].head(5).tolist()}")

    # 过滤掉解析失败的行
    kinase_db = kinase_db[kinase_db["Position_num"].notna()]
    kinase_db["Position_num"] = kinase_db["Position_num"].astype(int)

    # 构建映射：激酶 -> 底物集合
    kinase_sets = {}

    for _, row in kinase_db.iterrows():
        kinase = row["Kinase"]
        epsd_id = row["EPSD_ID"]
        position = row["Position_num"]

        # 创建底物标识符 (与预测端一致: EPSD_ID_数字)
        substrate_key = f"{epsd_id}_{position}"

        if kinase not in kinase_sets:
            kinase_sets[kinase] = set()
        kinase_sets[kinase].add(substrate_key)

    print(f"  Built mapping for {len(kinase_sets)} kinases")

    # 统计每个激酶的底物数
    substrate_counts = {k: len(v) for k, v in kinase_sets.items()}
    top_kinases = sorted(substrate_counts.items(), key=lambda x: -x[1])[:5]
    print(f"  Top 5 kinases by substrate count:")
    for k, v in top_kinases:
        print(f"    {k}: {v} substrates")

    # 保存映射到 JSON
    kinase_sets_serializable = {k: list(v) for k, v in kinase_sets.items()}
    with open(KINASE_SETS_FILE, 'w') as f:
        json.dump(kinase_sets_serializable, f, indent=2)
    print(f"  Saved kinase sets to: {KINASE_SETS_FILE}")

    return kinase_sets


def get_background_substrates(kinase_db):
    """
    获取背景底物集合（所有已知底物）
    """
    kinase_db = kinase_db.copy()
    kinase_db["EPSD_ID"] = kinase_db["EPSD_ID"].str.upper().str.strip()

    # 标准化 Position 为纯数字
    kinase_db["Position_num"] = kinase_db["Position"].apply(_extract_numeric_position)
    kinase_db = kinase_db[kinase_db["Position_num"].notna()]

    sites = set()
    for _, row in kinase_db.iterrows():
        epsd_id = row["EPSD_ID"]
        position = row["Position_num"]
        substrate_key = f"{epsd_id}_{position}"
        sites.add(substrate_key)

    return sites


# ========== KSEA Statistical Functions ==========
def hypergeometric_enrichment_test(
    predicted_sites,
    known_sites,
    background_sites,
    kinase_name
):
    """
    超几何检验计算富集显著性

    参数:
        predicted_sites: 模型预测的底物位点集合
        known_sites: 该激酶的已知底物位点集合
        background_sites: 背景底物位点集合
        kinase_name: 激酶名称（用于日志）

    返回:
        dict: {p_value, enrichment_score, overlap_count, ...}
    """
    # 计算重叠
    overlap = predicted_sites & known_sites
    overlap_count = len(overlap)

    # 集合大小
    N = len(background_sites)  # 背景总数
    m = len(known_sites)       # 激酶的已知底物数
    n = len(predicted_sites)    # 预测的底物数

    # 如果没有重叠或预测为空，返回默认值
    if overlap_count == 0 or n == 0 or m == 0:
        return {
            "kinase": kinase_name,
            "known_substrates": m,
            "predicted_matches": 0,
            "p_value": 1.0,
            "enrichment_score": 0.0,
            "log2_ES": 0.0,
            "overlap_sites": []
        }

    # 超几何检验
    # P(X >= k) 其中 X ~ Hypergeometric(N, m, n)
    try:
        # sf(k-1, M, n, N) 计算 P(X >= k)
        p_value = stats.hypergeom.sf(overlap_count - 1, N, m, n)
    except Exception as e:
        print(f"  Warning: Hypergeometric test failed for {kinase_name}: {e}")
        p_value = 1.0

    # 富集分数 = (重叠数/预测数) / (已知底物数/背景总数)
    observed_ratio = overlap_count / n if n > 0 else 0
    expected_ratio = m / N if N > 0 else 0
    enrichment_score = observed_ratio / expected_ratio if expected_ratio > 0 else 0

    # log2 富集分数
    log2_ES = np.log2(enrichment_score + 1e-10)

    return {
        "kinase": kinase_name,
        "known_substrates": m,
        "predicted_matches": overlap_count,
        "p_value": p_value,
        "enrichment_score": enrichment_score,
        "log2_ES": log2_ES,
        "overlap_sites": list(overlap)
    }


def run_ksea(predictions_df, kinase_db):
    """
    运行完整的 KSEA 分析

    参数:
        predictions_df: 模型预测结果 DataFrame
        kinase_db: 激酶-底物数据库 DataFrame

    返回:
        DataFrame: KSEA 结果
    """
    print("\n" + "=" * 70)
    print("  Running KSEA Analysis")

    # Step 1: 构建激酶-底物映射
    kinase_sets = build_kinase_substrate_mapping(kinase_db)
    background_sites = get_background_substrates(kinase_db)

    print(f"\nBackground substrates: {len(background_sites)}")

    # Step 2: 提取预测的底物位点
    predictions_df = predictions_df.copy()
    predictions_df["EPSD_ID"] = predictions_df["EPSD_ID"].str.upper().str.strip()

    # 创建底物标识符集合: "EPSD_ID_POSITION"
    predicted_sites = set()
    for _, row in predictions_df.iterrows():
        if pd.notna(row["EPSD_ID"]) and pd.notna(row["Position"]):
            substrate_key = f"{row['EPSD_ID']}_{row['Position']}"
            predicted_sites.add(substrate_key)

    print(f"Predicted substrate sites: {len(predicted_sites)}")

    # Step 3: 对每个激酶进行富集检验
    print(f"\nRunning enrichment tests for {len(kinase_sets)} kinases...")
    results = []

    for kinase, known_sites in kinase_sets.items():
        result = hypergeometric_enrichment_test(
            predicted_sites,
            known_sites,
            background_sites,
            kinase
        )
        results.append(result)

    results_df = pd.DataFrame(results)

    # Step 4: 多重检验校正 (Benjamini-Hochberg FDR)
    print("\nApplying Benjamini-Hochberg FDR correction...")
    rejected, pvals_corrected, _, _ = multipletests(
        results_df["p_value"].values,
        alpha=FDR_THRESHOLD,
        method="fdr_bh"
    )
    results_df["FDR"] = pvals_corrected
    results_df["significant"] = rejected

    # Step 5: 排序
    results_df = results_df.sort_values("p_value")

    # Step 6: 保存完整结果
    results_df.to_csv(RESULTS_FILE, index=False)
    print(f"\nResults saved to: {RESULTS_FILE}")

    return results_df


# ========== Visualization Functions ==========
def plot_ksea_results(results_df, output_dir):
    """
    生成 KSEA 结果可视化
    """
    try:
        import matplotlib
        matplotlib.use('Agg')  # Non-interactive backend
        import matplotlib.pyplot as plt
        import seaborn as sns

        print("\nGenerating visualizations...")

        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False

        # Top 20 by p-value
        top_results = results_df.nsmallest(20, "p_value")

        # Figure 1: 富集分数和显著性条形图
        fig, axes = plt.subplots(1, 2, figsize=(14, 8))

        # 富集分数条形图
        ax1 = axes[0]
        colors_es = ['#d73027' if sig else '#4575b4' for sig in top_results["significant"]]
        y_pos = np.arange(len(top_results))
        bars = ax1.barh(
            y_pos,
            top_results["enrichment_score"].values[::-1],
            color=colors_es[::-1],
            alpha=0.8
        )
        ax1.set_yticks(y_pos)
        ax1.set_yticklabels(top_results["kinase"].values[::-1], fontsize=9)
        ax1.set_xlabel("Enrichment Score", fontsize=11)
        ax1.set_title("Top 20 Kinases by Enrichment Score", fontsize=12)
        ax1.axvline(x=1.0, color='gray', linestyle='--', alpha=0.5, label='ES=1')
        ax1.legend()

        # -log10(p-value) 条形图
        ax2 = axes[1]
        colors_pval = ['#d73027' if sig else '#4575b4' for sig in top_results["significant"]]
        ax2.barh(
            y_pos,
            -np.log10(top_results["p_value"].values[::-1] + 1e-300),
            color=colors_pval[::-1],
            alpha=0.8
        )
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(top_results["kinase"].values[::-1], fontsize=9)
        ax2.set_xlabel("-log10(p-value)", fontsize=11)
        ax2.set_title("Top 20 Kinases by Significance", fontsize=12)
        ax2.axvline(x=-np.log10(FDR_THRESHOLD), color='#d73027', linestyle='--',
                   alpha=0.7, label=f'FDR={FDR_THRESHOLD}')
        ax2.legend()

        plt.tight_layout()
        plt.savefig(output_dir / "ksea_top20_enrichment.png", dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {output_dir / 'ksea_top20_enrichment.png'}")

        # Figure 2: 火山图
        fig, ax = plt.subplots(figsize=(10, 8))

        # 分离显著和非显著
        sig_results = results_df[results_df["significant"]]
        nonsig_results = results_df[~results_df["significant"]]

        # 绘制非显著点
        ax.scatter(
            nonsig_results["log2_ES"],
            -np.log10(nonsig_results["p_value"] + 1e-300),
            c='#808080', alpha=0.4, s=30, label=f'Not significant (n={len(nonsig_results)})'
        )

        # 绘制显著点
        ax.scatter(
            sig_results["log2_ES"],
            -np.log10(sig_results["p_value"] + 1e-300),
            c='#d73027', alpha=0.8, s=60,
            label=f'Significant (n={len(sig_results)})'
        )

        # 标注 Top 5
        top5 = results_df.nsmallest(5, "p_value")
        for _, row in top5.iterrows():
            ax.annotate(
                row["kinase"],
                (row["log2_ES"], -np.log10(row["p_value"] + 1e-300)),
                fontsize=9, fontweight='bold',
                xytext=(5, 5), textcoords='offset points'
            )

        ax.set_xlabel("log2(Enrichment Score)", fontsize=12)
        ax.set_ylabel("-log10(p-value)", fontsize=12)
        ax.set_title("KSEA Volcano Plot", fontsize=14)
        ax.axhline(y=-np.log10(FDR_THRESHOLD), color='#d73027', linestyle='--',
                  alpha=0.7, linewidth=1.5, label=f'FDR = {FDR_THRESHOLD}')
        ax.axvline(x=0, color='gray', linestyle='-', alpha=0.3)
        ax.legend(loc='upper right')

        plt.savefig(output_dir / "ksea_volcano.png", dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {output_dir / 'ksea_volcano.png'}")

        # Figure 3: Top kinases predicted matches
        fig, ax = plt.subplots(figsize=(10, 6))
        top_match = results_df.nlargest(20, "predicted_matches")
        ax.barh(
            top_match["kinase"].values[::-1],
            top_match["predicted_matches"].values[::-1],
            color='#4575b4', alpha=0.8
        )
        ax.set_xlabel("Number of Predicted Matches", fontsize=11)
        ax.set_title("Top 20 Kinases by Predicted Match Count", fontsize=12)
        for i, (v, sig) in enumerate(zip(
            top_match["predicted_matches"].values[::-1],
            top_match["significant"].values[::-1]
        )):
            color = '#d73027' if sig else '#333333'
            ax.text(v + 0.1, i, str(v), va='center', fontsize=8, color=color)
        plt.tight_layout()
        plt.savefig(output_dir / "ksea_top20_matches.png", dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  Saved: {output_dir / 'ksea_top20_matches.png'}")

    except ImportError as e:
        print(f"Warning: Could not generate plots (missing library): {e}")
        print("Install matplotlib and seaborn for visualization")


def generate_summary_report(results_df, output_dir):
    """
    生成文本格式的分析报告
    """
    print("\n" + "=" * 70)
    print("  KSEA Analysis Summary")
    print("=" * 70)

    total_kinases = len(results_df)
    significant_kinases = results_df[results_df["significant"]].shape[0]

    summary_text = f"""
KSEA (Kinase Substrate Enrichment Analysis) Report
===================================================
Analysis Date: 2026-06-05

Data Summary:
  - Background substrates: See ksea_results.csv
  - Kinases tested: {total_kinases}
  - Significant kinases (FDR < {FDR_THRESHOLD}): {significant_kinases}

Thresholds:
  - p-value threshold: {PVALUE_THRESHOLD}
  - FDR threshold: {FDR_THRESHOLD}

Top 10 Enriched Kinases (by p-value):
--------------------------------------
"""
    summary_text += results_df.nsmallest(10, "p_value").to_string(index=False)

    summary_text += f"""

Top 10 by Predicted Matches:
--------------------------------------
"""
    summary_text += results_df.nlargest(10, "predicted_matches").to_string(index=False)

    summary_text += f"""

Top 10 by Enrichment Score:
--------------------------------------
"""
    summary_text += results_df.nlargest(10, "enrichment_score").to_string(index=False)

    with open(SUMMARY_FILE, 'w') as f:
        f.write(summary_text)

    print(summary_text)
    print(f"\nSummary saved to: {SUMMARY_FILE}")

    return summary_text

def load_kinase_database_phosphoelm(filepath):
    """
    读取 Phospho.ELM dump 文件，返回包含 'UniProt', 'Position', 'Kinase' 的 DataFrame
    """
    df = pd.read_csv(filepath, sep='\t', comment='#', header=0,
                     dtype={'position': str, 'code': str, 'acc': str})
    
    # 检查列
    required = ['acc', 'position', 'code', 'kinases', 'species']
    for col in required:
        if col not in df.columns:
            raise KeyError(f"Missing column: {col}")
    
    # 只保留人类
    df = df[df['species'].str.contains('Homo sapiens', case=False, na=False)]
    
    # 拆分激酶（可能多个激酶在同一行，空格分隔）
    # 我们展开每行，每个激酶单独一行
    rows = []
    for _, row in df.iterrows():
        kinases = str(row['kinases']).strip()
        if pd.isna(kinases) or kinases == '':
            continue
        # 激酶名称可能包含括号内容，去除（如 "PAK2 (p21-activated kinase 2)" → "PAK2"）
        kinase_list = [k.strip().split('(')[0].strip() for k in kinases.split() if k.strip()]
        for kin in kinase_list:
            rows.append({
                'UniProt': row['acc'],
                'Position': int(row['position']),
                'Kinase': kin.upper(),
                'AA': row['code'],
                'Source': 'PhosphoELM'
            })
    
    db_df = pd.DataFrame(rows)
    db_df = db_df.drop_duplicates()  # 去重
    return db_df

def get_background_substrates(kinase_db):
    return {f"{row['UniProt']}_{row['Position']}" for _, row in kinase_db.iterrows()}

def build_kinase_substrate_mapping(kinase_db):
    kinase_sets = {}
    for _, row in kinase_db.iterrows():
        key = f"{row['UniProt']}_{row['Position']}"
        kinase_sets.setdefault(row['Kinase'], set()).add(key)
    return kinase_sets

# ========== Main Workflow ==========
def main():
    """Main KSEA analysis workflow"""
    print("=" * 70)
    print("  KSEA (Kinase Substrate Enrichment Analysis)")
    print("  Kinase-Diffusion Model Validation")
    print("=" * 70)

    # Step 1: 加载数据
    predictions_df = load_model_predictions(PREDICTION_FILE)
    # kinase_db = load_kinase_database(KINASE_DB_FILE)
    kinase_db = load_kinase_database_phosphoelm('ksa_data/phosphoELM_all_2015-04.dump')

    # Step 2: 检查必需列
    if "Substrate_site" not in predictions_df.columns:
        print("\nERROR: Predictions file must have 'Substrate_site' column")
        return

    required_db_cols = ["EPSD_ID", "Kinase", "Position"]
    missing_cols = [c for c in required_db_cols if c not in kinase_db.columns]
    if missing_cols:
        print(f"\nERROR: Database file missing columns: {missing_cols}")
        return

    # Step 3: 运行 KSEA
    results_df = run_ksea(predictions_df, kinase_db)

    # Step 4: 生成可视化
    plot_ksea_results(results_df, OUTPUT_DIR)

    # Step 5: 生成报告
    generate_summary_report(results_df, OUTPUT_DIR)

    # 打印显著结果摘要
    sig_results = results_df[results_df["significant"]]
    if len(sig_results) > 0:
        print(f"\n{'='*70}")
        print(f"  SIGNIFICANTLY ENRICHED KINASES (FDR < {FDR_THRESHOLD}): {len(sig_results)}")
        print(f"{'='*70}")
        print(sig_results[["kinase", "known_substrates", "predicted_matches",
                          "enrichment_score", "p_value", "FDR"]].to_string(index=False))

    print("\n" + "=" * 70)
    print("  KSEA Analysis Completed!")
    print("=" * 70)
    print(f"\nOutput files:")
    print(f"  - {RESULTS_FILE}")
    print(f"  - {KINASE_SETS_FILE}")
    print(f"  - {SUMMARY_FILE}")
    print(f"  - {OUTPUT_DIR / 'ksea_top20_enrichment.png'}")
    print(f"  - {OUTPUT_DIR / 'ksea_volcano.png'}")
    print(f"  - {OUTPUT_DIR / 'ksea_top20_matches.png'}")


if __name__ == "__main__":
    main()