#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""导出图里的位点名与 15-mer 窗口为 npz，供 build_struct_prior 在无 torch_geometric 的解释器下读取。

用法（WSL 项目根目录，必须用 /usr/bin/python3）：
    /usr/bin/python3 data_prep/dump_site_mers.py
输出：origin_data/kinoplex/site_mers.npz（sites / mers 两个 unicode 数组）
"""

import os

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GRAPH = os.path.join(ROOT, 'origin_data/joint_hetero_graph_motif.pt')
OUT = os.path.join(ROOT, 'origin_data/kinoplex/site_mers.npz')
ALPHA = 'ACDEFGHIKLMNPQRSTVWY'


def main():
    data = torch.load(GRAPH, weights_only=False)
    sites = [str(s) for s in data['site'].node_names]
    mers = []
    for row in data['site'].window:
        letters = ''.join(ALPHA[int(x) - 1] if 1 <= int(x) <= 20 else '_'
                          for x in row.tolist())
        mers.append(letters[8:23])
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT,
                        sites=np.array(sites, dtype='<U64'),
                        mers=np.array(mers, dtype='<U15'))
    print(f'位点 {len(sites)}，窗口异常 {sum(1 for m in mers if "_" in m)}')
    print(f'已写入 {OUT}')


if __name__ == '__main__':
    main()
