"""step4 主分析：SenNet 肺单核供体级共表达、表达覆盖与预测概率一致性（独立证据，不改 step3）。"""
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy import stats

ROOT = "/mnt/d/PhosphatePredict"
OUT = os.path.join(ROOT, "aging_analysis/step4_results")
PRED = os.path.join(ROOT, "prediction/kinase_substrate_predictions.csv")
MAP = os.path.join(ROOT, "origin_data/mapping_epsd_to_gene.csv")
STRICT = os.path.join(ROOT, "aging_analysis/step3_results/high_confidence_strict.csv")

sys.path.insert(0, os.path.join(ROOT, "data_prep"))
from kinase_names import KinaseNamer

os.makedirs(OUT, exist_ok=True)
log_path = os.path.join(OUT, "logs", "step4_analysis_%s.log" % time.strftime("%Y%m%d_%H%M%S"))
os.makedirs(os.path.dirname(log_path), exist_ok=True)

LIT = {"LATS2-CDKN1A": "A", "MAPK1-SMAD1": "A", "MAPK1-PLA2G4A": "A", "LATS2-AMOTL2": "A",
       "RPS6KA5-HMGN1": "A", "ROCK1-VIM": "A", "STK25-CCM2": "B"}
LIT_D = {"MAPK1-CREM", "RPS6KA5-FOXO1", "CDK5-AKIRIN2", "MTOR-PSME3",
         "MAP2K1-SNCA", "PRKCZ-ADARB1"}


def log(msg):
    line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def load_matrix():
    mat = pd.read_csv(os.path.join(OUT, "sennet_expression_matrix.csv"), index_col=0)
    return np.log1p(mat).T


def load_cohort():
    return pd.read_csv(os.path.join(OUT, "sennet_cohort.csv"))


def load_predictions(bins_sample=15000):
    kept = []
    reader = pd.read_csv(PRED, chunksize=500000)
    for chunk in reader:
        chunk["bin"] = np.floor(chunk.probability.values * 10).clip(0, 9) / 10
        for b, g in chunk.groupby("bin"):
            n = bins_sample if b < 0.5 else len(g)
            kept.append(g if n >= len(g) else g.sample(n, random_state=42))
    return pd.concat(kept, ignore_index=True)


def pair_stats(M, ik, isub, min_donors=10):
    X = M[:, ik].T
    Y = M[:, isub].T
    mask = (X > 0) & (Y > 0) & np.isfinite(X) & np.isfinite(Y)
    n = mask.sum(axis=1)
    r = np.full(len(n), np.nan)
    ok = n >= min_donors
    if ok.any():
        Xo = np.where(mask, X, 0.0)[ok]
        Yo = np.where(mask, Y, 0.0)[ok]
        nn = n[ok].astype(float)
        sx = Xo.sum(1)
        sy = Yo.sum(1)
        sxx = (Xo ** 2).sum(1)
        syy = (Yo ** 2).sum(1)
        sxy = (Xo * Yo).sum(1)
        cov = sxy - sx * sy / nn
        vx = sxx - sx ** 2 / nn
        vy = syy - sy ** 2 / nn
        with np.errstate(invalid="ignore", divide="ignore"):
            r[ok] = cov / np.sqrt(vx * vy)
    p = np.full(len(n), np.nan)
    dfree = n - 2
    good = ok & np.isfinite(r) & (dfree > 0)
    if good.any():
        t = r[good] * np.sqrt(dfree[good] / (1 - r[good] ** 2).clip(1e-12))
        p[good] = 2 * stats.t.sf(np.abs(t), dfree[good])
    return r, p, n


def bh(p):
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    idx = np.where(ok)[0]
    order = idx[np.argsort(p[idx])]
    m = len(order)
    ranked = p[order] * m / (np.arange(m) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out[order] = np.clip(ranked, 0, 1)
    return out


def residualize(Mv, coh):
    """扣除供体测序深度与年龄的线性影响，得到稳健共表达用的残差表达。"""
    D = np.column_stack([np.ones(len(coh)), np.log(coh.total_counts.values), coh.age.values])
    beta, *_ = np.linalg.lstsq(D, Mv, rcond=None)
    return Mv - D @ beta


def main():
    M = load_matrix()
    coh = load_cohort().set_index("donor_uuid").loc[list(M.index)].reset_index()
    genes = list(M.columns)
    gidx = {g: i for i, g in enumerate(genes)}
    Mv = M.values
    Mres = residualize(Mv, coh)
    log("供体 %d 个，基因 %d 个" % (Mv.shape[0], Mv.shape[1]))

    namer = KinaseNamer.load()
    epsd = pd.read_csv(MAP)
    epsd_map = dict(zip(epsd.epsd_id, epsd.gene_symbol))

    pred = load_predictions()
    pred["epsd"] = pred.site.str.split("_").str[0]
    pred["substrate_gene"] = pred.epsd.map(epsd_map)
    pred["kinase_canon"] = pred.kinase.map(lambda k: namer.canonical(k) or k)
    log("预测样本 %d 行，二值映射缺失 %d" % (len(pred), int(pred.substrate_gene.isna().sum())))

    det = (Mv > 0)
    cov = pd.DataFrame({"gene": genes,
                        "n_donors_detected": det.sum(axis=0),
                        "detect_rate": det.mean(axis=0),
                        "mean_log1p_cpm": Mv.mean(axis=0)})
    cov.sort_values("detect_rate", ascending=False).to_csv(os.path.join(OUT, "sennet_gene_coverage.csv"), index=False)

    pairs = pred.dropna(subset=["substrate_gene"]).copy()
    pairs = pairs[(pairs.kinase_canon.isin(genes)) & (pairs.substrate_gene.isin(genes))]
    log("进入评估的预测对 %d" % len(pairs))
    ik = pairs.kinase_canon.map(gidx).values
    isub = pairs.substrate_gene.map(gidx).values
    r, p, n = pair_stats(Mv, ik, isub)
    ra, pa, _ = pair_stats(Mres, ik, isub)
    pairs["n_donors"], pairs["r_sennet"], pairs["p_sennet"] = n, r, p
    pairs["p_adj"] = bh(p)
    pairs["r_adj"], pairs["p_adj_adj"] = ra, bh(pa)
    pairs["support"] = np.where((pairs.r_sennet > 0) & (pairs.p_adj < 0.05), "support",
                        np.where((pairs.r_sennet < 0) & (pairs.p_adj < 0.05), "reverse", "ns"))
    pairs["support_adj"] = np.where((pairs.r_adj > 0) & (pairs.p_adj_adj < 0.05), "support",
                            np.where((pairs.r_adj < 0) & (pairs.p_adj_adj < 0.05), "reverse", "ns"))

    keep = ["kinase", "kinase_canon", "site", "substrate_gene", "probability",
            "n_donors", "r_sennet", "p_sennet", "p_adj", "support",
            "r_adj", "p_adj_adj", "support_adj", "bin"]
    pairs[keep].to_csv(os.path.join(OUT, "sennet_pair_coexpression.csv"), index=False)

    high = pairs[pairs.probability >= 0.5]
    log("prob>=0.5 可评估 %d 对，support %.3f，reverse %.3f，r 中位 %.3f；校正后 support %.3f，r 中位 %.3f" % (
        len(high), (high.support == "support").mean(), (high.support == "reverse").mean(),
        high.r_sennet.median(), (high.support_adj == "support").mean(), high.r_adj.median()))

    rows = []
    for b, g in pairs.groupby("bin"):
        rows.append({"prob_bin": round(float(b), 1), "n_pairs": len(g),
                     "n_evaluable": int(g.r_sennet.notna().sum()),
                     "support_rate": (g.support == "support").mean(),
                     "reverse_rate": (g.support == "reverse").mean(),
                     "r_median": g.r_sennet.median(),
                     "absr_median": g.r_sennet.abs().median(),
                     "support_rate_adj": (g.support_adj == "support").mean(),
                     "r_median_adj": g.r_adj.median()})
    cal = pd.DataFrame(rows).sort_values("prob_bin")
    cal.to_csv(os.path.join(OUT, "sennet_prediction_calibration.csv"), index=False)

    ev = pairs.dropna(subset=["r_sennet"])
    rho, prho = stats.spearmanr(ev.probability, ev.r_sennet.abs())
    ev2 = pairs.dropna(subset=["r_sennet", "r_adj"])
    rho2, prho2 = stats.spearmanr(ev2.probability, ev2.r_adj.abs())
    hi = cal.iloc[-1]
    lo = cal.iloc[0]
    log("Spearman(probability, |r|) = %.3f (p=%.2e)；校正后 %.3f (p=%.2e)" % (rho, prho, rho2, prho2))

    strict = pd.read_csv(STRICT, usecols=["kinase", "site", "substrate_gene", "probability", "total_score"])
    add = pairs.drop_duplicates(subset=["kinase", "site"])[["kinase", "site", "r_sennet", "n_donors", "support"]]
    strict = strict.merge(add, on=["kinase", "site"], how="left")
    strict = strict.rename(columns={"r_sennet": "sennet_r", "support": "sennet_support"})
    strict["sennet_support"] = strict["sennet_support"].fillna("unmapped")
    strict.sort_values("sennet_r", ascending=False, na_position="last").to_csv(
        os.path.join(OUT, "sennet_step3_check.csv"), index=False)
    log("step3 严格名单 %d 条，其中拿到 SenNet r 的 %d 条" % (len(strict), int(strict.sennet_r.notna().sum())))

    rel = pairs.groupby(["kinase_canon", "substrate_gene"]).agg(
        r=("r_sennet", "median"), r_adj=("r_adj", "median"),
        sup=("support", lambda s: (s == "support").mean()),
        sup_adj=("support_adj", lambda s: (s == "support").mean()),
        rev=("support", lambda s: (s == "reverse").mean()), n=("n_donors", "max"),
        prob=("probability", "max"), sites=("site", lambda s: "/".join(sorted(set(s))))).reset_index()
    rel["lit"] = [LIT.get("%s-%s" % (k, s), "D" if "%s-%s" % (k, s) in LIT_D else "na")
                  for k, s in zip(rel.kinase_canon, rel.substrate_gene)]
    rel = rel.sort_values(["lit", "r"], key=lambda x: x.map({"A": 0, "B": 1, "D": 2, "na": 3}) if x.name == "lit" else x)
    rel.to_csv(os.path.join(OUT, "sennet_relation_summary.csv"), index=False)

    lit = rel[rel.lit.isin(["A", "B"])]
    dcl = rel[rel.lit == "D"]
    rep = []
    rep.append("# step4 SenNet 肺单核分析报告\n")
    rep.append("数据：%d 份成人（≥18 岁）人源肺单核 `expr.h5ad`，供体级伪 bulk（log1p CPM），供体年龄 %.1f–%.1f 岁（中位 %.1f），细胞数中位 %d。\n" % (
        len(coh), coh.age.min(), coh.age.max(), coh.age.median(), int(coh.n_cells.median())))
    rep.append("## 1. 表达覆盖\n")
    rep.append("- 基因总数 %d；在 ≥90%% 供体检出的基因 %d 个，≥50%% 供体 %d 个。\n" % (
        len(cov), (cov.detect_rate >= 0.9).sum(), (cov.detect_rate >= 0.5).sum()))
    rep.append("- 预测对进入评估 %d 个（激酶或底物不在矩阵中的已剔除），可算 r 的 %d 个。\n" % (
        len(pairs), int(pairs.r_sennet.notna().sum())))
    rep.append("## 2. 供体级共表达（n≥10 供体）\n")
    rep.append("- prob≥0.5 的 %d 对：共表达支持 %.1f%%、反向 %.1f%%，r 中位 %.3f。\n" % (
        len(high), 100 * (high.support == "support").mean(), 100 * (high.support == "reverse").mean(),
        high.r_sennet.median()))
    rep.append("- 同一批对扣除测序深度与供体年龄后：支持 %.1f%%，r 中位 %.3f。\n" % (
        100 * (high.support_adj == "support").mean(), high.r_adj.median()))
    rep.append("- 全部分箱 r 中位 %.3f，绝对值中位 %.3f。\n" % (ev.r_sennet.median(), ev.r_sennet.abs().median()))
    rep.append("\n## 3. 预测概率一致性\n\n| prob 箱 | 可评估对 | 支持率 | 支持率（校正） | r 中位 | r 中位（校正） |\n|---|---:|---:|---:|---:|---:|\n")
    for _, x in cal.iterrows():
        rep.append("| %.1f–%.1f | %d | %.3f | %.3f | %.3f | %.3f |\n" % (
            x.prob_bin, x.prob_bin + 0.1, x.n_evaluable, x.support_rate, x.support_rate_adj,
            x.r_median, x.r_median_adj))
    rep.append("\nSpearman(probability, |r_sennet|) = %.3f（p = %.2e），扣除深度与年龄后 %.3f（p = %.2e）；最高箱支持率 %.3f，最低箱 %.3f。\n" % (
        rho, prho, rho2, prho2, hi.support_rate, lo.support_rate))
    rep.append("\n## 4. 文献等级对照\n")
    rep.append("- A/B 类 %d 个关系：r 中位 %.3f（校正 %.3f），支持率 %.3f；D 类 %d 个：r 中位 %.3f（校正 %.3f），支持率 %.3f。\n" % (
        len(lit), lit.r.median(), lit.r_adj.median(), lit.sup.mean(),
        len(dcl), dcl.r.median(), dcl.r_adj.median(), dcl.sup.mean()))
    rep.append("\n| 关系 | 位点 | prob | n | r_sennet | r（校正） | 支持率 | 文献 |\n|---|---|---:|---:|---:|---:|---:|---|\n")
    for _, x in rel[rel.lit != "na"].iterrows():
        rep.append("| %s–%s | %s | %.3f | %d | %.3f | %.3f | %.2f | %s |\n" % (
            x.kinase_canon, x.substrate_gene, x.sites, x.prob, x.n, x.r, x.r_adj, x.sup, x.lit))
    rep.append("\n## 5. 解读\n")
    rep.append("- 肺单核的供体级共表达整体偏正（prob≥0.5 支持率 %.0f%%），这是单核伪 bulk 的常态：细胞类型组成与文库深度同时决定两个基因的表达，因此**支持率高本身不构成磷酸化关系验证**，只有相对比较才有意义。\n" % (
        100 * (high.support == "support").mean()))
    rep.append("- 预测概率与共表达强度几乎无关（|r| 的 ρ=%.3f，最高/最低箱支持率差 %.1f 个百分点）：模型分数在独立肺单核组织上不携带可用的表达层排序信息。\n" % (
        rho, 100 * (hi.support_rate - lo.support_rate)))
    core = rel[rel.lit != "na"]
    pos = core[(core.r > 0.5) & (core.sup >= 0.99)]
    neg = core.drop(pos.index)
    rep.append("- %d 个核心关系中 %d 个在肺单核获得正向支持（r>0.5 且全部位点 FDR 显著）：%s；未达标的为 %s；A/B 类与 D 类的差距（%.2f vs %.2f）不足以区分文献等级。\n" % (
        len(core), len(pos), "、".join("%s–%s(%.2f)" % (x.kinase_canon, x.substrate_gene, x.r) for _, x in pos.iterrows()),
        "、".join("%s–%s(%.2f)" % (x.kinase_canon, x.substrate_gene, x.r) for _, x in neg.iterrows()),
        lit.r.median(), dcl.r.median()))
    rep.append("- 预测文件 %.1f%% 的行无法映射到基因（EPSD 缺 gene_symbol），这部分关系在表达层完全不可评估，属数据覆盖缺口而非阴性结果。\n" % (
        100 * pred.substrate_gene.isna().mean()))
    rep.append("\n## 6. 口径\n")
    rep.append("- r 为供体间 Pearson（log1p CPM，只在两基因均检出的供体上算），BH-FDR 跨全部评估对；支持＝r>0 且 p_adj<0.05。校正列先对 log1p CPM 回归掉 log(总计数) 与年龄，再算同一套指标。\n")
    rep.append("- 单供体仅取 1 个数据集（多区域未合并），不与 step3 分数合并，不改 step1–3 任何文件。\n")
    with open(os.path.join(OUT, "step4_report.md"), "w", encoding="utf-8") as fh:
        fh.write("".join(rep))
    log("报告 → %s" % os.path.join(OUT, "step4_report.md"))


if __name__ == "__main__":
    main()
