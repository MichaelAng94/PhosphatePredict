"""扩展层语境覆盖补充运行（step4 补充）：用扩展边中未覆盖的（激酶, 底物基因）对重算 SenNet 关系级共表达。

口径与 analysis 主流程一致（供体级 Pearson、残差校正、BH-FDR、关系级取位点中位），
复用已缓存的肺单核表达矩阵，输出 sennet_relation_summary_ext.csv，不覆盖旧摘要。
"""

import importlib.util
import os
import sys
import time

PROJECT_ROOT = "/mnt/d/PhosphatePredict"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd

OUT = os.path.join(PROJECT_ROOT, "aging_analysis/step4_results")
EDGES_FILE = os.path.join(PROJECT_ROOT, "network/results/extension_edges.csv.gz")
OLD_SUMMARY = os.path.join(OUT, "sennet_relation_summary.csv")
OUTPUT_FILE = os.path.join(OUT, "sennet_relation_summary_ext.csv")

spec = importlib.util.spec_from_file_location(
    "step4", os.path.join(PROJECT_ROOT, "aging_analysis/aging_analysis_step4_sennet_analysis.py"))
step4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(step4)


def build_extension_pairs(genes, old_relations):
    edges = pd.read_csv(EDGES_FILE, dtype=str)
    edges = edges[~edges["kinase"].str.startswith("FAMILY_")]
    edges = edges[edges["gene_is_ortholog"].fillna("False").str.lower().isin(["false", "0", ""])]
    edges = edges[edges["substrate_gene"].notna() & (edges["substrate_gene"] != "")]
    pairs = edges[["kinase", "site", "substrate_gene", "core_probability"]].drop_duplicates(
        subset=["kinase", "site"])
    keep = [(k, g) not in old_relations for k, g in zip(pairs.kinase, pairs.substrate_gene)]
    pairs = pairs[keep]
    pairs = pairs[pairs.kinase.isin(genes) & pairs.substrate_gene.isin(genes)]
    step4.log("扩展边对 %d（非家族、人源、去重），待补充 %d" % (len(edges), len(pairs)))
    return pairs


def main():
    log_path = os.path.join(OUT, "logs", "step4_ext_%s.log" % time.strftime("%Y%m%d_%H%M%S"))
    step4.log_path = log_path

    M = step4.load_matrix()
    coh = step4.load_cohort().set_index("donor_uuid").loc[list(M.index)].reset_index()
    Mv = M.values
    Mres = step4.residualize(Mv, coh)
    genes = list(M.columns)
    gidx = {g: i for i, g in enumerate(genes)}
    step4.log("供体 %d 个，基因 %d 个" % (Mv.shape[0], Mv.shape[1]))

    old = pd.read_csv(OLD_SUMMARY, usecols=["kinase_canon", "substrate_gene"])
    old_relations = set(zip(old.kinase_canon, old.substrate_gene))
    pairs = build_extension_pairs(genes, old_relations)
    if pairs.empty:
        sys.exit("错误: 没有待补充的关系")

    ik = pairs.kinase.map(gidx).values
    isub = pairs.substrate_gene.map(gidx).values
    r, p, n = step4.pair_stats(Mv, ik, isub)
    ra, pa, _ = step4.pair_stats(Mres, ik, isub)
    pairs["n_donors"], pairs["r_sennet"], pairs["p_sennet"] = n, r, p
    pairs["p_adj"] = step4.bh(p)
    pairs["r_adj"], pairs["p_adj_adj"] = ra, step4.bh(pa)
    pairs["support"] = np.where((pairs.r_sennet > 0) & (pairs.p_adj < 0.05), "support",
                        np.where((pairs.r_sennet < 0) & (pairs.p_adj < 0.05), "reverse", "ns"))
    pairs["support_adj"] = np.where((pairs.r_adj > 0) & (pairs.p_adj_adj < 0.05), "support",
                            np.where((pairs.r_adj < 0) & (pairs.p_adj_adj < 0.05), "reverse", "ns"))
    pairs["probability"] = pd.to_numeric(pairs.core_probability, errors="coerce")
    rela = pairs.groupby(["kinase", "substrate_gene"]).agg(
        r=("r_sennet", "median"), r_adj=("r_adj", "median"),
        sup=("support", lambda s: (s == "support").mean()),
        sup_adj=("support_adj", lambda s: (s == "support").mean()),
        rev=("support", lambda s: (s == "reverse").mean()), n=("n_donors", "max"),
        prob=("probability", "max"), sites=("site", lambda s: "/".join(sorted(set(s))))).reset_index()
    rela = rela.rename(columns={"kinase": "kinase_canon"})
    rela["lit"] = "na"
    rela = rela[["kinase_canon", "substrate_gene", "r", "r_adj", "sup", "sup_adj", "rev", "n",
                 "prob", "sites", "lit"]]
    rela.to_csv(OUTPUT_FILE, index=False)
    step4.log("结果已保存: %s，%d 个关系 / %d 个位点；有 SenNet r 的关系 %d" % (
        OUTPUT_FILE, len(rela), len(pairs), int(rela.r.notna().sum())))


if __name__ == "__main__":
    main()
