#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1: 把 ESMC per-residue 窗口表示写入图（data['site'].window_residue）。

前置：origin_data/esmc_extractor.py --per-residue 对 all_windows.fasta 提取
      （每窗口保存末层 [31, 1152] float16 于 residue_out/）。

流程：
  1. 双级匹配：位点节点名直配（EP0021246_S298 ↔ .npy 文件名）→
     图 window 整数序列反解后按序列串借同序列代表嵌入（应对提取侧按序列去重）→
     仍缺失零填充（告警）；
  2. PCA 降维（IncrementalPCA，默认 1152→128，保留主要方差、图文件 ~88MB float16）；
  3. 写 data['site'].window_residue [num_site, 31, pca_dim] float16，保存回同一图文件。

用法（WSL 项目根目录）:
    python3 data_prep/add_residue_features.py                # 幂等，重复运行跳过
    python3 data_prep/add_residue_features.py --force       # 强制重建
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

GRAPH_PATH = str(PROJECT_ROOT / "origin_data/joint_hetero_graph_motif.pt")
FASTA_PATH = str(PROJECT_ROOT / "origin_data/phosphosite_windows.fasta")   # 注释位点窗口集（~3.7 万条）；
# 注意不要用 all_windows.fasta（全蛋白组 2000 万+ S/T/Y 窗口，提取成本放大千倍且无必要）
EMB_DIR = str(PROJECT_ROOT / "origin_data/substate/residue_out/")

AA_ORDER = 'ACDEFGHIKLMNPQRSTVWY'   # 与 data_prep/add_motif_features.py 一致（字母序，1..20）


def load_fasta_map(fasta_file):
    """返回 {窗口序列串: 代表位点名}（同序列去重时保留第一个代表）。"""
    seq_map, name, seq = {}, None, []
    with open(fasta_file) as fp:
        for line in fp:
            line = line.strip()
            if line.startswith('>'):
                if name is not None and seq:
                    seq_map.setdefault(''.join(seq), name)
                name, seq = line[1:].split()[0], []
            elif line:
                seq.append(line)
    if name is not None and seq:
        seq_map.setdefault(''.join(seq), name)
    return seq_map


def window_to_seq(win_row):
    """整数窗口 [31] → 序列串（0=填充跳过），用于与 fasta 序列对齐。"""
    return ''.join(AA_ORDER[i - 1] for i in win_row.tolist() if 1 <= i <= 20)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--graph', default=GRAPH_PATH)
    ap.add_argument('--fasta', default=FASTA_PATH)
    ap.add_argument('--emb-dir', default=EMB_DIR)
    ap.add_argument('--pca-dim', type=int, default=128)
    ap.add_argument('--force', action='store_true', help='已有 window_residue 时也强制重建')
    args = ap.parse_args()

    data = torch.load(args.graph, map_location='cpu', weights_only=False)
    site_names = list(data['site'].node_names)
    window = getattr(data['site'], 'window', None)
    if window is None:
        print('图中缺少 data[\"site\"].window——先运行 data_prep/add_motif_features.py')
        sys.exit(1)
    if hasattr(data['site'], 'window_residue') and not args.force:
        print('window_residue 已存在（--force 重建），跳过')
        return

    n, motif_len = window.shape
    emb_dir = Path(args.emb_dir)
    if not emb_dir.is_dir():
        print(f'per-residue 嵌入目录不存在: {emb_dir}\n'
              f'先运行: python3 origin_data/esmc_extractor.py --fasta {args.fasta} '
              f'--out {emb_dir} --per-residue')
        sys.exit(1)

    # 逐位点的 per-residue 表示先按 1152 维收集，匹配后再 PCA
    seq_map = load_fasta_map(args.fasta)     # 序列串 -> 代表名
    name_map = {}                            # 位点名 -> .npy 路径（直配 + 序列代表）
    for p in emb_dir.glob('*.npy'):
        name_map[p.stem] = p

    feats = {}
    n_direct = n_seqrep = 0
    win_np = window.numpy()
    for i in range(n):
        sname = site_names[i]
        if sname in name_map:
            feats[i] = name_map[sname]; n_direct += 1
            continue
        seq = window_to_seq(win_np[i])
        rep = seq_map.get(seq)
        if rep is not None and rep in name_map:
            feats[i] = name_map[rep]; n_seqrep += 1
    n_missing = n - len(feats)
    print(f'匹配: 位点名直配 {n_direct}，序列代表匹配 {n_seqrep}，缺失 {n_missing}（零填充）')
    if n_missing > 0.05 * n:
        print('警告: 超过 5% 位点缺失 per-residue 嵌入，确认提取是否完整')

    # 加载并堆叠 → [n, 31, 1152]
    d_model = None
    arr = np.zeros((n, motif_len, 1), dtype=np.float16)   # 占位，下面按实际 d_model 重分配
    loaded = {}
    for i, path in feats.items():
        d = np.load(path, allow_pickle=True).item()
        res = d.get('residue')
        if res is None or res.ndim != 2:
            n_missing += 1
            continue
        if d_model is None:
            d_model = res.shape[1]
            arr = np.zeros((n, motif_len, d_model), dtype=np.float16)
        L = min(res.shape[0], motif_len)
        arr[i, :L] = res[:L]
        loaded[i] = True
    print(f'per-residue 维度: {d_model}，实际加载 {len(loaded)} 个位点')

    # PCA 降维（增量 fit，避免一次性 34 万 × 1152 float32 占内存）
    from sklearn.decomposition import IncrementalPCA
    idx = sorted(loaded)
    flat = arr[idx].reshape(-1, d_model).astype(np.float32)
    pca = IncrementalPCA(n_components=args.pca_dim, batch_size=8192)
    pca.fit(flat)
    explained = float(pca.explained_variance_ratio_.sum())
    out = np.zeros((n, motif_len, args.pca_dim), dtype=np.float16)
    red = pca.transform(flat).astype(np.float16)
    out[idx] = red.reshape(len(idx), motif_len, args.pca_dim)   # 扁平(N*L,D) 还原回 (N,L,D)
    print(f'PCA {d_model} -> {args.pca_dim}（保留方差 {explained:.1%}）')

    data['site'].window_residue = torch.from_numpy(out)   # [num_site, 31, pca_dim] float16
    torch.save(data, args.graph)
    size_mb = out.nbytes / 1e6
    print(f'已写入 window_residue 并保存图: {args.graph}（{size_mb:.0f} MB）')


if __name__ == '__main__':
    main()
