"""step4 数据准备：SenNet 肺单核 h5ad → 供体级伪 bulk 表达矩阵（h5py 直读，不依赖 anndata）。"""
import h5py
import os
import time
import numpy as np
import pandas as pd

ROOT = "/mnt/d/PhosphatePredict"
DATA = os.path.join(ROOT, "aging_analysis/sennet_data")
META = os.path.join(DATA, "_meta")
OUT = os.path.join(ROOT, "aging_analysis/step4_results")

os.makedirs(OUT, exist_ok=True)
log_path = os.path.join(OUT, "logs", "step4_prepare_%s.log" % time.strftime("%Y%m%d_%H%M%S"))
os.makedirs(os.path.dirname(log_path), exist_ok=True)


def log(msg):
    line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def read_symbols(h5):
    var = h5["var"]
    idx_key = "_index" if "_index" in var else var.attrs.get("_index", "_index")
    if isinstance(idx_key, bytes):
        idx_key = idx_key.decode()
    names = [b.decode() if isinstance(b, bytes) else str(b) for b in var[idx_key][:]]
    node = var["hugo_symbol"] if "hugo_symbol" in var else None
    if isinstance(node, h5py.Dataset):
        codes = node[:]
        cats = var["__categories/hugo_symbol"][:]
    elif isinstance(node, h5py.Group):
        codes = node["codes"][:]
        cats = node["categories"][:]
    else:
        codes, cats = None, None
    if codes is not None:
        cats = [c.decode() if isinstance(c, bytes) else str(c) for c in cats]
        sym = [cats[c] if 0 <= c < len(cats) else None for c in codes]
    else:
        sym = [None] * len(names)
    return names, sym


def build_ens_map(paths):
    """跨数据集补全 ENSG→symbol（部分数据集 hugo_symbol 大量缺失）。"""
    ens_map = {}
    for path in paths:
        with h5py.File(path, "r") as h5:
            names, sym = read_symbols(h5)
        for n, s in zip(names, sym):
            if s:
                ens_map.setdefault(n.split(".")[0], s)
    return ens_map


def pseudobulk(path, ens_map=None):
    with h5py.File(path, "r") as h5:
        X = h5["X"]
        enc = X.attrs.get("encoding-type", "csr_matrix")
        if isinstance(enc, bytes):
            enc = enc.decode()
        n_cells, n_genes = (int(v) for v in X.attrs["shape"])
        data = X["data"][:]
        indices = X["indices"][:]
        indptr = X["indptr"][:]
        names, sym = read_symbols(h5)
    ens_map = ens_map or {}
    sym = [s if s else ens_map.get(n.split(".")[0], n.split(".")[0]) for s, n in zip(sym, names)]
    if enc.startswith("csc"):
        import scipy.sparse as sp
        mat = sp.csc_matrix((data, indices, indptr), shape=(n_genes, n_cells))
        counts = np.asarray(mat.sum(axis=1)).ravel().astype(np.float64)
        n_cells_expressing = np.asarray((mat > 0).sum(axis=1)).ravel().astype(np.int64)
    else:
        counts = np.zeros(n_genes, dtype=np.float64)
        np.add.at(counts, indices, data)
        n_cells_expressing = np.bincount(indices, minlength=n_genes).astype(np.int64)
    total = counts.sum()
    df = pd.DataFrame({"symbol": sym, "ensembl": names, "counts": counts,
                       "n_cells_expr": n_cells_expressing})
    df = df.groupby("symbol", as_index=False).agg(
        counts=("counts", "sum"), n_cells_expr=("n_cells_expr", "max"),
        ensembl=("ensembl", "first"))
    df["cpm"] = df["counts"] / total * 1e6 if total else 0.0
    return df, n_cells, total


def main():
    cohort = pd.read_csv(os.path.join(META, "cohort_raw.csv"))
    plan = pd.read_csv(os.path.join(META, "download_plan.csv"))
    rows, mats, det = [], [], []
    paths = [os.path.join(DATA, u, "expr.h5ad") for u in plan.dataset_uuid]
    paths = [p for p in paths if os.path.exists(p)]
    ens_map = build_ens_map(paths)
    log("ENSG→symbol 映射补全 %d 条（来自 %d 个数据集）" % (len(ens_map), len(paths)))
    for _, rec in plan.iterrows():
        uuid = rec.dataset_uuid
        path = os.path.join(DATA, uuid, "expr.h5ad")
        if not os.path.exists(path):
            log("  缺文件 %s" % path)
            continue
        t0 = time.time()
        df, n_cells, total = pseudobulk(path, ens_map)
        log("  %s 细胞 %d 基因 %d 总计数 %.0f（%.1fs）" % (uuid, n_cells, len(df), total, time.time() - t0))
        df["dataset_uuid"] = uuid
        df["donor_uuid"] = rec.donor_uuid
        det.append(df[["dataset_uuid", "donor_uuid", "symbol", "counts", "n_cells_expr"]])
        mat = df.set_index("symbol")["cpm"].rename(uuid)
        mats.append(mat)
        rows.append({"dataset_uuid": uuid, "donor_uuid": rec.donor_uuid, "age": rec.age,
                     "sex": rec.sex, "n_cells": n_cells, "n_genes": len(df),
                     "total_counts": total, "file_mb": os.path.getsize(path) / 1024 / 1024})
    coh = pd.DataFrame(rows)
    coh.to_csv(os.path.join(OUT, "sennet_cohort.csv"), index=False)
    if not mats:
        log("没有可用的 h5ad，退出")
        return
    cpm = pd.concat(mats, axis=1)
    donor_cpm = cpm.T.groupby(coh.set_index("dataset_uuid").donor_uuid).mean().T
    donor_cpm = donor_cpm.fillna(0.0)
    donor_cpm.index.name = "symbol"
    donor_cpm.to_csv(os.path.join(OUT, "sennet_expression_matrix.csv"))
    det = pd.concat(det, ignore_index=True)
    det.to_csv(os.path.join(OUT, "sennet_dataset_gene_counts.csv.gz"), index=False, compression="gzip")
    log("供体 %d 个，基因 %d 个；矩阵 → %s" % (donor_cpm.shape[1], donor_cpm.shape[0],
        os.path.join(OUT, "sennet_expression_matrix.csv")))
    log("供体级细胞数 %d–%d（中位 %d）" % (coh.n_cells.min(), coh.n_cells.max(), int(coh.n_cells.median())))


if __name__ == "__main__":
    main()
