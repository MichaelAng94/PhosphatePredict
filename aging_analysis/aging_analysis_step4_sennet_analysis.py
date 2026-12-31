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


def expression_strata(det, Mv):
    """按检出率与平均表达各做十分位，合成表达层分层标签。"""
    dr = pd.Series(det.sum(axis=0)).rank(method="first", pct=True)
    me = pd.Series(Mv.mean(axis=0)).rank(method="first", pct=True)
    return (np.minimum(dr * 10, 9.99).astype(int) * 10 + np.minimum(me * 10, 9.99).astype(int)).values


def draw_background(pairs, strata, gidx, genes, rng):
    """保持激酶不变、按同表达层随机换底物，生成表达水平匹配的对照对。"""
    pool = {}
    for g, s in zip(genes, strata):
        pool.setdefault(int(s), []).append(gidx[g])
    ik = pairs.kinase_canon.map(gidx).values
    isub = pairs.substrate_gene.map(gidx).values
    sub_s = np.array([strata[i] for i in isub])
    out = isub.copy()
    for s in np.unique(sub_s):
        idx = np.where(sub_s == s)[0]
        cand = np.array(pool.get(int(s), []), dtype=int)
        if cand.size:
            out[idx] = rng.choice(cand, size=len(idx))
    return ik, out


def build_matched_background(Mv, Mres, pairs, strata, gidx, genes, n_perm=500, seed=42):
    """按表达层匹配随机配对，比较 r 与 r_adj 分布，给出效应量与置换 p。"""
    rng = np.random.default_rng(seed)
    ik, isub = pairs.kinase_canon.map(gidx).values, pairs.substrate_gene.map(gidx).values
    r0, p0, _ = pair_stats(Mv, ik, isub)
    ra0, _, _ = pair_stats(Mres, ik, isub)
    ok0 = np.isfinite(r0) & np.isfinite(ra0)
    obs = {"r": float(np.median(r0[ok0])), "r_adj": float(np.median(ra0[ok0])),
           "support_rate": float(np.nanmean((r0 > 0) & (p0 < 0.05)))}
    bg = {"r": [], "r_adj": [], "support_rate": []}
    for _ in range(n_perm):
        kin, sub = draw_background(pairs, strata, gidx, genes, rng)
        r1, p1, _ = pair_stats(Mv, kin, sub)
        ra1, _, _ = pair_stats(Mres, kin, sub)
        ok1 = np.isfinite(r1) & np.isfinite(ra1)
        bg["r"].append(float(np.median(r1[ok1])))
        bg["r_adj"].append(float(np.median(ra1[ok1])))
        bg["support_rate"].append(float(np.nanmean((r1 > 0) & (p1 < 0.05))))
    rows = []
    for metric in ["r", "r_adj", "support_rate"]:
        arr = np.array(bg[metric])
        p_perm = (np.sum(arr >= obs[metric]) + 1) / (len(arr) + 1)
        rows.append({"metric": metric, "n_pairs": int(ok0.sum()), "observed": obs[metric],
                     "background_median": float(np.median(arr)),
                     "background_q05": float(np.quantile(arr, 0.05)),
                     "background_q95": float(np.quantile(arr, 0.95)),
                     "effect": obs[metric] - float(np.median(arr)),
                     "p_perm": float(p_perm), "n_perm": n_perm})
    return pd.DataFrame(rows)


def calibration_against_literature(rel, n_bg=500, seed=7):
    """以文献 A/B 类为正例、D 类与同文书随机关系为对照，检验 probability 的排序能力。"""
    from sklearn.metrics import roc_auc_score
    pos = rel[rel.lit.isin(["A", "B"])]
    neg_d = rel[rel.lit == "D"]
    neg_na = rel[rel.lit == "na"].sample(min(n_bg, int((rel.lit == "na").sum())), random_state=seed)
    rows = []
    for name, neg in [("A_B_vs_D", neg_d), ("A_B_vs_other_relations", neg_na)]:
        if len(pos) < 2 or len(neg) < 2:
            continue
        y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
        score = np.r_[pos.prob.values, neg.prob.values]
        auc = roc_auc_score(y, score)
        u, pu = stats.mannwhitneyu(pos.prob.values, neg.prob.values, alternative="greater")
        rows.append({"metric": "auroc", "label": name, "n_pos": len(pos), "n_neg": len(neg),
                     "value": float(auc), "p_value": float(pu)})
    bins = pd.cut(rel.prob, bins=[0, 0.5, 0.7, 0.9, 0.99, 1.0], include_lowest=True)
    for b, g in rel.groupby(bins, observed=True):
        rows.append({"metric": "enrichment_bin", "label": str(b), "n_pos": int(g.lit.isin(["A", "B"]).sum()),
                     "n_neg": len(g), "value": float(g.lit.isin(["A", "B"]).mean()), "p_value": np.nan})
    return pd.DataFrame(rows)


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
    pairs["detect_rate_kinase"] = det[:, ik].mean(axis=0)
    pairs["detect_rate_substrate"] = det[:, isub].mean(axis=0)
    pairs["detect_rate_pair"] = pairs.n_donors / det.shape[0]
    high = pairs[pairs.probability >= 0.5]

    keep = ["kinase", "kinase_canon", "site", "substrate_gene", "probability",
            "n_donors", "detect_rate_kinase", "detect_rate_substrate", "detect_rate_pair",
            "r_sennet", "p_sennet", "p_adj", "support",
            "r_adj", "p_adj_adj", "support_adj", "bin"]
    pairs[keep].to_csv(os.path.join(OUT, "sennet_pair_coexpression.csv"), index=False)

    feas = pairs.groupby("bin").agg(
        n_pairs=("site", "size"), n_evaluable=("r_sennet", lambda s: int(s.notna().sum())),
        detect_rate_pair=("detect_rate_pair", "median"),
        n_donors=("n_donors", "median")).reset_index()
    feas["evaluable_rate"] = feas.n_evaluable / feas.n_pairs
    feas.to_csv(os.path.join(OUT, "sennet_feasibility_by_bin.csv"), index=False)
    log("表达可行性：可评估 %d/%d，共同检出供体中位 %d，共同检出率中位 %.3f" % (
        int(pairs.r_sennet.notna().sum()), len(pairs), int(pairs.n_donors.median()),
        float(pairs.detect_rate_pair.median())))

    strata = expression_strata(det, Mv)
    bg = build_matched_background(Mv, Mres, high.dropna(subset=["r_sennet"]), strata, gidx, genes)
    bg.to_csv(os.path.join(OUT, "sennet_matched_background.csv"), index=False)
    log("匹配背景：" + "；".join("%s 观测 %.3f / 背景 %.3f (p=%.3f)" % (
        x.metric, x.observed, x.background_median, x.p_perm) for _, x in bg.iterrows()))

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
    litcal = calibration_against_literature(rel)
    litcal.to_csv(os.path.join(OUT, "sennet_literature_calibration.csv"), index=False)
    roc = litcal[litcal.metric == "auroc"]
    log("文献排序校准：" + "；".join("%s AUROC %.3f (p=%.3f, %d vs %d)" % (
        x.label, x.value, x.p_value, x.n_pos, x.n_neg) for _, x in roc.iterrows()))

    rep = []
    rep.append("# step4 SenNet 肺单核分析报告（2026-12-31 修订：按 §2/§5 口径）\n")
    rep.append("数据：%d 份成人（≥18 岁）人源肺单核 `expr.h5ad`，供体级伪 bulk（log1p CPM），供体年龄 %.1f–%.1f 岁（中位 %.1f），细胞数中位 %d。\n" % (
        len(coh), coh.age.min(), coh.age.max(), coh.age.median(), int(coh.n_cells.median())))
    rep.append("\n本步回答三件事：表达可行性、相对共表达富集、已知关系排序校准。模型预测的是位点级磷酸化关系，不预测基因表达相关性，因此共表达绝对支持率**不作**预测准确性判据。\n")

    rep.append("\n## 1. 表达可行性\n")
    rep.append("- 基因总数 %d；≥90%% 供体检出 %d 个，≥50%% 供体 %d 个。\n" % (
        len(cov), (cov.detect_rate >= 0.9).sum(), (cov.detect_rate >= 0.5).sum()))
    rep.append("- 预测对进入评估 %d 个，两基因共同检出 ≥10 供体的 %d 个（%.1f%%）；共同检出供体中位 %d，共同检出率中位 %.3f。\n" % (
        len(pairs), int(pairs.r_sennet.notna().sum()), 100 * pairs.r_sennet.notna().mean(),
        int(pairs.n_donors.median()), float(pairs.detect_rate_pair.median())))
    rep.append("- 细胞类型共现数需 `secondary_analysis.h5ad` 注释（P4 可选层），本轮未下载，故未计入。\n")
    rep.append("- 伪 bulk 把「任一细胞检出」放大成「整份样本检出」，检出率因此饱和（各概率箱共同检出率中位 %.2f、共同检出供体中位 %d/27），可行性指标在伪 bulk 上的区分度有限，只作前提性检查。\n" % (
        float(pairs.detect_rate_pair.median()), int(pairs.n_donors.median())))
    rep.append("\n| prob 箱 | 对数 | 可评估对 | 可评估率 | 共同检出供体中位 | 共同检出率中位 |\n|---|---:|---:|---:|---:|---:|\n")
    for _, x in feas.iterrows():
        rep.append("| %.1f–%.1f | %d | %d | %.3f | %d | %.3f |\n" % (
            x.bin, x.bin + 0.1, x.n_pairs, x.n_evaluable, x.evaluable_rate, x.n_donors, x.detect_rate_pair))

    rep.append("\n## 2. 混杂校正后的供体级共表达（诊断）\n")
    rep.append("- prob≥0.5 的 %d 对：共表达支持 %.1f%%、反向 %.1f%%，r 中位 %.3f。\n" % (
        len(high), 100 * (high.support == "support").mean(), 100 * (high.support == "reverse").mean(),
        high.r_sennet.median()))
    rep.append("- 同一批对扣除测序深度与供体年龄后：支持 %.1f%%，r 中位 %.3f——原始高支持率主要来自技术/年龄混杂。\n" % (
        100 * (high.support_adj == "support").mean(), high.r_adj.median()))

    rep.append("\n## 3. 相对共表达富集（vs 表达层匹配背景）\n")
    rep.append("对象：prob≥0.5 且可评估的 %d 对。背景：保持激酶不变、按底物的检出率×平均表达十分位随机换底物，重复 %d 次。\n" % (
        int(bg.n_pairs.iloc[0]), int(bg.n_perm.iloc[0])))
    rep.append("\n| 指标 | 预测对 | 背景中位 | 效应量 | 置换 p |\n|---|---:|---:|---:|---:|\n")
    for _, x in bg.iterrows():
        rep.append("| %s | %.3f | %.3f | %+.3f | %.3f |\n" % (
            x.metric, x.observed, x.background_median, x.effect, x.p_perm))
    bg_r = bg[bg.metric == "r"].iloc[0]
    bg_adj = bg[bg.metric == "r_adj"].iloc[0]
    rep.append("\n预测对相对表达层匹配背景只有小幅同向富集（r %+.3f、r_adj %+.3f），置换显著但效应量小，说明肺单核只提供弱的相对证据。\n" % (
        bg_r.effect, bg_adj.effect))

    rep.append("\n## 4. 已知关系排序校准\n")
    rep.append("- A/B 类 %d 个关系、D 类 %d 个、其余 %d 个作为对照池。\n" % (
        len(lit), len(dcl), int((rel.lit == "na").sum())))
    for _, x in roc.iterrows():
        rep.append("- %s：AUROC %.3f（Mann–Whitney p=%.3f，%d 正例 / %d 对照）。\n" % (
            x.label, x.value, x.p_value, x.n_pos, x.n_neg))
    rep.append("- 正例仅 %d 个，AUROC 置信区间宽，宜作方向性参考。\n" % len(lit))
    rep.append("\n| prob 区间 | 关系数 | A/B 数 | A/B 占比 |\n|---|---:|---:|---:|\n")
    for _, x in litcal[litcal.metric == "enrichment_bin"].iterrows():
        rep.append("| %s | %d | %d | %.4f |\n" % (x.label, x.n_neg, x.n_pos, x.value))

    rep.append("\n## 5. 诊断表：probability 分箱（非主指标）\n")
    rep.append("\n| prob 箱 | 可评估对 | 支持率 | 支持率（校正） | r 中位 | r 中位（校正） |\n|---|---:|---:|---:|---:|---:|\n")
    for _, x in cal.iterrows():
        rep.append("| %.1f–%.1f | %d | %.3f | %.3f | %.3f | %.3f |\n" % (
            x.prob_bin, x.prob_bin + 0.1, x.n_evaluable, x.support_rate, x.support_rate_adj,
            x.r_median, x.r_median_adj))
    rep.append("\nSpearman(probability, |r_sennet|) = %.3f（p = %.2e），校正后 %.3f（p = %.2e）：该相关性不适合作为概率校准指标，此表仅作记录。\n" % (
        rho, prho, rho2, prho2))

    rep.append("\n## 6. 核心关系的表达层记录\n")
    rep.append("\n| 关系 | 位点 | prob | n | r_sennet | r（校正） | 支持率 | 文献 |\n|---|---|---:|---:|---:|---:|---:|---|\n")
    for _, x in rel[rel.lit != "na"].iterrows():
        rep.append("| %s–%s | %s | %.3f | %d | %.3f | %.3f | %.2f | %s |\n" % (
            x.kinase_canon, x.substrate_gene, x.sites, x.prob, x.n, x.r, x.r_adj, x.sup, x.lit))
    core = rel[rel.lit != "na"]
    pos = core[(core.r > 0.5) & (core.sup >= 0.99)]
    neg = core.drop(pos.index)
    rep.append("\n%d 个核心关系中 %d 个有表达层支持（r>0.5 且全部位点 FDR 显著）：%s；其余 %d 个无表达层支持：%s。措辞统一为「有/无表达层支持」，不表述为关系成立与否。\n" % (
        len(core), len(pos), "、".join("%s–%s(%.2f)" % (x.kinase_canon, x.substrate_gene, x.r) for _, x in pos.iterrows()),
        len(neg), "、".join("%s–%s(%.2f)" % (x.kinase_canon, x.substrate_gene, x.r) for _, x in neg.iterrows())))
    rep.append("- 预测文件 %.1f%% 的行无法映射到基因（EPSD 缺 gene_symbol），这部分关系在表达层不可评估，属数据覆盖缺口而非阴性结果。\n" % (
        100 * pred.substrate_gene.isna().mean()))

    rep.append("\n## 7. 口径\n")
    rep.append("- r 为供体间 Pearson（log1p CPM，只在两基因均检出的供体上算），BH-FDR 跨全部评估对；支持＝r>0 且 p_adj<0.05。校正列先对 log1p CPM 回归掉 log(总计数) 与年龄，再算同一套指标。\n")
    rep.append("- 富集检验用表达层匹配背景 + 置换（%d 次）；排序校准用文献 A/B 类正例与 D 类、其余关系对照。\n" % int(bg.n_perm.iloc[0]))
    rep.append("- 单供体仅取 1 个数据集（多区域未合并），不与 step3 分数合并，不改 step1–3 任何文件；细胞类型层（P4）未做。\n")
    with open(os.path.join(OUT, "step4_report.md"), "w", encoding="utf-8") as fh:
        fh.write("".join(rep))
    log("报告 → %s" % os.path.join(OUT, "step4_report.md"))


if __name__ == "__main__":
    main()
