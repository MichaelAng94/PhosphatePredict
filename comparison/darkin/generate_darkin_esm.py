#!/usr/bin/env python3
"""
======================================================================
【ESMC conda 环境专用】生成 DARKIN 激酶 ESMC 嵌入
======================================================================
直接复用 origin_data/esmc_extractor.py 中的 fasta2esm() 方法：
1. 从 Curated_557_kinase_dataset.csv 构造 fasta 文件
2. 调用 esmc_extractor.fasta2esm() 生成 .npy 嵌入文件
3. 对 repr_layers=[34, 35, 36] 三层取平均
4. 按 kinase_ids 顺序拼接，缓存为 .pt 文件

【输出文件】
  darkin/cache/esmc_embeddings.pt
      → torch.Tensor [N, 1152]，N = train + val + test 激酶数
  darkin/cache/kinase_id_order.csv
      → 按行对应 esmc_embeddings.pt 的第 i 行是哪个 kinase

【使用方式】
    conda activate <你的 ESMC 环境>
    cd /Users/houji/Documents/GitHub/Kinase-Diffusion
    python3 generate_darkin_esm.py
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
    'darkin'
)
RANDOM_SEED = 12345
CACHE_DIR = os.path.join(DARKIN_ROOT, 'cache')
os.makedirs(CACHE_DIR, exist_ok=True)


def main():
    # 1. 收集所有激酶 ID (train + val + test，保证 ZSL 中三集合的激酶都覆盖)
    data_dir = os.path.join(DARKIN_ROOT, f'datasets/random_seed_{RANDOM_SEED}/ZSL')

    train_kinases = set(
        pd.read_csv(os.path.join(data_dir, f'train_kinases_random_seed_{RANDOM_SEED}.csv'))['Kinase']
    )
    val_kinases = set(
        pd.read_csv(os.path.join(data_dir, f'ZSL_validation_kinases_random_seed_{RANDOM_SEED}.csv'))['Kinase']
    )
    test_kinases = set(
        pd.read_csv(os.path.join(data_dir, f'ZSL_test_kinases_random_seed_{RANDOM_SEED}.csv'))['Kinase']
    )
    all_kinase_ids = sorted(train_kinases | val_kinases | test_kinases)
    logging.info(f"训练激酶: {len(train_kinases)}, 验证激酶: {len(val_kinases)}, 测试激酶: {len(test_kinases)}")
    logging.info(f"总计激酶: {len(all_kinase_ids)}")

    # 2. 检查缓存是否存在
    cache_path = os.path.join(CACHE_DIR, 'esmc_embeddings.pt')
    if os.path.exists(cache_path):
        logging.info(f"缓存已存在: {cache_path}")
        embs = torch.load(cache_path, weights_only=False)
        logging.info(f"缓存形状: {embs.shape}")
        logging.info("如需重新生成，请先删除缓存文件。")
        return

    # 3. 加载激酶域序列
    kinase_df = pd.read_csv(os.path.join(DARKIN_ROOT, 'data_files/Curated_557_kinase_dataset.csv'))
    kinase_seq_map = OrderedDict()
    for _, row in kinase_df.iterrows():
        kid = row['Entry']
        seq = str(row.get('kinase_domain', ''))
        if not seq or seq == 'nan' or len(seq) < 10:
            seq = 'A' * 100
        kinase_seq_map[kid] = seq

    # 4. 构造 fasta 文件
    fasta_path = os.path.join(CACHE_DIR, 'darkin_kinases.fasta')
    with open(fasta_path, 'w') as f:
        for kid in all_kinase_ids:
            seq = kinase_seq_map.get(kid, 'A' * 100)
            f.write(f">{kid}\n{seq}\n")
    logging.info(f"Fasta 文件: {fasta_path}")

    # 5. 调用 esmc_extractor.fasta2esm() 生成嵌入
    #    fasta2esm() 读取 fasta_path，每个激酶输出一个 .npy 文件到 output_dir
    import origin_data.esmc_extractor as extractor

    output_dir = os.path.join(CACHE_DIR, 'esmc_npy')
    logging.info(f"调用 fasta2esm()，输出目录: {output_dir}")
    extractor.fasta2esm(fasta_path, output_dir)

    # 6. 按 all_kinase_ids 顺序拼接嵌入（三层平均）
    logging.info("拼接嵌入 (layers 34, 35, 36 平均)...")
    embeddings = []
    failed = []
    repr_layers = [34, 35, 36]  # ESMC-600M 最后三层

    for kid in all_kinase_ids:
        safe_name = kid.replace('/', '_').replace('\\', '_').replace(':', '_')
        npy_path = os.path.join(output_dir, f"{safe_name}.npy")
        if not os.path.exists(npy_path):
            logging.warning(f"  缺失: {kid}，用零向量填充")
            failed.append(kid)
            dim = embeddings[-1].shape[0] if embeddings else 1152
            embeddings.append(np.zeros(dim))
            continue

        result = np.load(npy_path, allow_pickle=True).item()
        emb = np.mean([result['mean'][l] for l in repr_layers], axis=0)  # [dim]
        embeddings.append(emb)

    if failed:
        logging.warning(f"共 {len(failed)} 个激酶缺失，已用零向量填充")

    esm_embeddings = torch.tensor(np.array(embeddings), dtype=torch.float32)
    logging.info(f"ESMC 嵌入形状: {esm_embeddings.shape}")  # [N, 1152]

    # 7. 缓存 .pt 文件
    torch.save(esm_embeddings, cache_path)
    logging.info(f"嵌入已缓存: {cache_path}")

    # 8. 保存激酶 ID 顺序 (第 i 行对应 esmc_embeddings.pt 的第 i 行)
    pd.DataFrame({'kinase_id': all_kinase_ids}).to_csv(
        os.path.join(CACHE_DIR, 'kinase_id_order.csv'), index=False
    )
    logging.info(f"激酶顺序已保存: {CACHE_DIR}/kinase_id_order.csv")
    logging.info("完成！")


if __name__ == '__main__':
    main()
