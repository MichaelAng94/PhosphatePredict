#!/usr/bin/env python3
"""
======================================================================
【ESMC conda 环境专用】生成 DARKIN 底物位点 ESMC 嵌入
======================================================================
直接复用 origin_data/esmc_extractor.py 中的 fasta2esm() 方法：
1. 从 DARKIN train/val/test 数据集中收集所有唯一 15-mer 位点序列
2. 调用 esmc_extractor.fasta2esm() 生成 .npy 嵌入文件
3. 对 repr_layers=[34, 35, 36] 三层取平均
4. 按 site_ids 顺序拼接，缓存为 .pt 文件

【输出文件】
  darkin/darkin-main/Darkin_Dataset/cache/site_esmc_embeddings.pt
      → torch.Tensor [N, 1152]，N = 所有唯一位点数
  darkin/darkin-main/Darkin_Dataset/cache/site_id_order.csv
      → 按行对应 site_esmc_embeddings.pt 的第 i 行是哪个位点

【使用方式】
    conda activate <你的 ESMC 环境>
    cd /Users/houji/Documents/GitHub/Kinase-Diffusion
    python3 generate_darkin_site_esm.py
======================================================================
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import logging
from collections import OrderedDict

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

DARKIN_ROOT = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'darkin/darkin-main/Darkin_Dataset'
)
RANDOM_SEED = 12345
CACHE_DIR = os.path.join(DARKIN_ROOT, 'cache')
os.makedirs(CACHE_DIR, exist_ok=True)


def main():
    # 1. 从 train/val/test 收集所有唯一位点（去重）
    data_dir = os.path.join(DARKIN_ROOT, f'datasets/random_seed_{RANDOM_SEED}/ZSL')

    all_sites = OrderedDict()  # site_id -> 15-mer sequence
    for split in ['train', 'ZSL_validation', 'ZSL_test']:
        csv_path = os.path.join(
            data_dir,
            f'{split}_data_random_seed_{RANDOM_SEED}.csv'
            if split == 'train' else
            f'{split}_data_random_seed_{RANDOM_SEED}.csv'
        )
        # 修正文件名：train 用 train_data_...，val/test 用 ZSL_validation_data_... / ZSL_test_data_...
        if split == 'train':
            csv_path = os.path.join(data_dir, f'train_data_random_seed_{RANDOM_SEED}.csv')
        elif split == 'ZSL_validation':
            csv_path = os.path.join(data_dir, f'ZSL_validation_data_random_seed_{RANDOM_SEED}.csv')
        else:
            csv_path = os.path.join(data_dir, f'ZSL_test_data_random_seed_{RANDOM_SEED}.csv')

        df = pd.read_csv(csv_path)
        for _, row in df.iterrows():
            site_id = f"{row['SUB_ACC_ID']}_{row['SUB_MOD_RSD']}"
            seq = str(row['SITE_+/-7_AA'])
            # ESMC 不识别 '_'（padding），替换为 'X'（未知氨基酸）
            seq = seq.replace('_', 'X').replace('-', 'X')
            if site_id not in all_sites:
                all_sites[site_id] = seq

    site_ids = list(all_sites.keys())
    logging.info(f"唯一位点总数: {len(site_ids)}")

    # 2. 检查缓存是否存在
    cache_path = os.path.join(CACHE_DIR, 'site_esmc_embeddings.pt')
    if os.path.exists(cache_path):
        logging.info(f"缓存已存在: {cache_path}")
        embs = torch.load(cache_path, weights_only=False)
        logging.info(f"缓存形状: {embs.shape}")
        logging.info("如需重新生成，请先删除缓存文件。")
        return

    # 3. 构造 fasta 文件
    fasta_path = os.path.join(CACHE_DIR, 'darkin_sites.fasta')
    with open(fasta_path, 'w') as f:
        for sid in site_ids:
            seq = all_sites[sid]
            f.write(f">{sid}\n{seq}\n")
    logging.info(f"Fasta 文件: {fasta_path}")

    # 4. 调用 esmc_extractor.fasta2esm() 生成嵌入
    import origin_data.esmc_extractor as extractor

    output_dir = os.path.join(CACHE_DIR, 'site_esmc_npy')
    logging.info(f"调用 fasta2esm()，输出目录: {output_dir}")
    extractor.fasta2esm(fasta_path, output_dir)

    # 5. 按 site_ids 顺序拼接嵌入（三层平均）
    logging.info("拼接嵌入 (layers 34, 35, 36 平均)...")
    embeddings = []
    failed = []
    repr_layers = [34, 35, 36]  # ESMC-600M 最后三层

    for sid in site_ids:
        safe_name = sid.replace('/', '_').replace('\\', '_').replace(':', '_')
        npy_path = os.path.join(output_dir, f"{safe_name}.npy")
        if not os.path.exists(npy_path):
            logging.warning(f"  缺失: {sid}，用零向量填充")
            failed.append(sid)
            dim = embeddings[-1].shape[0] if embeddings else 1152
            embeddings.append(np.zeros(dim))
            continue

        result = np.load(npy_path, allow_pickle=True).item()
        emb = np.mean([result['mean'][l] for l in repr_layers], axis=0)  # [dim]
        embeddings.append(emb)

    if failed:
        logging.warning(f"共 {len(failed)} 个位点缺失，已用零向量填充")

    site_embeddings = torch.tensor(np.array(embeddings), dtype=torch.float32)
    logging.info(f"位点 ESMC 嵌入形状: {site_embeddings.shape}")  # [N, 1152]

    # 6. 缓存 .pt 文件
    torch.save(site_embeddings, cache_path)
    logging.info(f"嵌入已缓存: {cache_path}")

    # 7. 保存位点 ID 顺序 (第 i 行对应 site_esmc_embeddings.pt 的第 i 行)
    pd.DataFrame({'site_id': site_ids}).to_csv(
        os.path.join(CACHE_DIR, 'site_id_order.csv'), index=False
    )
    logging.info(f"位点顺序已保存: {CACHE_DIR}/site_id_order.csv")
    logging.info("完成！")


if __name__ == '__main__':
    main()