"""SenNet 队列构建与 h5ad 下载（step4 数据准备的前置，不改动 download_sennet_snRNAseq.py）。"""
import json
import os
import re
import sys
import time
import requests
import pandas as pd

ROOT = "/mnt/d/PhosphatePredict"
DATA = os.path.join(ROOT, "aging_analysis/sennet_data")
META = os.path.join(DATA, "_meta")
SEARCH = "https://search.api.sennetconsortium.org/param-search/datasets"
ENTITY = "https://entity.api.sennetconsortium.org/entities/"
ASSET = "https://assets.api.sennetconsortium.org/{uuid}/{name}"

os.makedirs(META, exist_ok=True)
log_path = os.path.join(DATA, "logs", "sennet_fetch_%s.log" % time.strftime("%Y%m%d_%H%M%S"))
os.makedirs(os.path.dirname(log_path), exist_ok=True)


def log(msg):
    line = "%s %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), msg)
    print(line, flush=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def fetch_datasets():
    cache = os.path.join(META, "lung_human_salmon.json")
    if os.path.exists(cache):
        return json.load(open(cache))
    params = {"dataset_type": "RNAseq [Salmon]", "status": "Published",
              "origin_samples.organ_hierarchy": "Lung", "sources.source_type": "Human"}
    r = requests.get(SEARCH, params=params, allow_redirects=False, timeout=120)
    if r.status_code in (301, 302, 303, 307, 308):
        url = re.search(r"https?://[^\s\"'<>]+", r.text).group(0)
        data = requests.get(url, timeout=300).json()
    else:
        data = r.json()
    json.dump(data, open(cache, "w"))
    return data


def ancestor_meta(uuid, cache_path):
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    if uuid in cache:
        return cache[uuid]
    info = {}
    for attempt in range(3):
        try:
            r = requests.get(ENTITY + uuid, timeout=60)
            if r.status_code == 200:
                md = r.json().get("metadata", {}) or {}
                info = {"assay_input_entity": md.get("assay_input_entity"),
                        "dataset_type": r.json().get("dataset_type"),
                        "title": r.json().get("title")}
                break
        except Exception as exc:
            info = {"error": str(exc)}
        time.sleep(2)
    cache[uuid] = info
    json.dump(cache, open(cache_path, "w"))
    return info


def asset_head(uuid, name):
    try:
        r = requests.head(ASSET.format(uuid=uuid, name=name), allow_redirects=True, timeout=60)
        return r.status_code, int(r.headers.get("Content-Length", 0))
    except Exception as exc:
        return -1, 0


def build_cohort():
    data = fetch_datasets()
    cache_path = os.path.join(META, "ancestor_cache.json")
    rows = []
    for i, d in enumerate(data, 1):
        src = (d.get("sources") or [{}])[0]
        mm = src.get("mapped_metadata", {}) or {}
        age = (mm.get("age") or {}).get("value") or [None]
        anc = (d.get("immediate_ancestors") or [{}])[0].get("uuid")
        info = ancestor_meta(anc, cache_path) if anc else {}
        files = [f.get("rel_path") for f in d.get("files", [])]
        rows.append({"dataset_uuid": d.get("uuid"), "title": d.get("title"),
                     "dataset_category": d.get("dataset_category"),
                     "donor_uuid": src.get("uuid"), "age": age[0],
                     "sex": ((mm.get("sex") or {}).get("value") or [None])[0],
                     "ancestor_uuid": anc,
                     "assay_input_entity": info.get("assay_input_entity"),
                     "has_expr": "expr.h5ad" in files,
                     "has_secondary": "secondary_analysis.h5ad" in files})
        if i % 25 == 0:
            log("  队列回溯 %d/%d" % (i, len(data)))
    df = pd.DataFrame(rows)
    out = os.path.join(META, "cohort_raw.csv")
    df.to_csv(out, index=False)
    log("队列表: %s（%d 条，单核 %d，供体 %d）" % (out, len(df),
        (df.assay_input_entity == "single nucleus").sum(), df.donor_uuid.nunique()))
    return df


def pick_downloads(df, adults_only=True):
    sn = df[(df.assay_input_entity == "single nucleus") & df.has_expr].copy()
    sn["age"] = pd.to_numeric(sn["age"], errors="coerce")
    if adults_only:
        sn = sn[sn["age"] >= 18]
    sn = sn.sort_values(["donor_uuid", "has_secondary", "dataset_uuid"], ascending=[True, False, True])
    return sn.drop_duplicates("donor_uuid")


def download(uuid, names=("expr.h5ad",)):
    outdir = os.path.join(DATA, uuid)
    os.makedirs(outdir, exist_ok=True)
    for name in names:
        path = os.path.join(outdir, name)
        url = ASSET.format(uuid=uuid, name=name)
        if os.path.exists(path) and os.path.getsize(path) > 0:
            with open(path, "rb") as fh:
                head = fh.read(6)
            if head.startswith(b"\x89HDF") or head[:1] == b"\x89":
                log("  已存在，跳过 %s" % path)
                continue
        tmp = path + ".part"
        pos = os.path.getsize(tmp) if os.path.exists(tmp) else 0
        headers = {"Range": "bytes=%d-" % pos} if pos else {}
        with requests.get(url, headers=headers, stream=True, timeout=300) as r:
            if r.status_code not in (200, 206):
                log("  下载失败 %s %s -> %s" % (uuid, name, r.status_code))
                continue
            mode = "ab" if pos and r.status_code == 206 else "wb"
            if mode == "wb":
                pos = 0
            with open(tmp, mode) as fh:
                for chunk in r.iter_content(1024 * 1024):
                    fh.write(chunk)
        os.replace(tmp, path)
        log("  已下载 %s (%.1f MB)" % (path, os.path.getsize(path) / 1024 / 1024))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "cohort"
    if cmd == "cohort":
        df = build_cohort()
        sel = pick_downloads(df)
        log("成人单核供体 %d 个待下载" % len(sel))
        sel[["dataset_uuid", "donor_uuid", "age", "sex", "has_secondary"]].to_csv(
            os.path.join(META, "download_plan.csv"), index=False)
    elif cmd == "download":
        plan = pd.read_csv(os.path.join(META, "download_plan.csv"))
        limit = int(sys.argv[2]) if len(sys.argv) > 2 else len(plan)
        for _, row in plan.head(limit).iterrows():
            log("下载 %s (age=%s)" % (row.dataset_uuid, row.age))
            download(row.dataset_uuid)
