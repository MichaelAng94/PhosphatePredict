#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
与 CoPheeKSA 进行对比评估
"""

import os, re, torch, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import logging

from model.hgt_transformer import HGTTransformer

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.FileHandler('data/esm_ns_training.log', mode='a', encoding='utf-8'),
        logging.StreamHandler()
    ]
)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

# ==================== 硬编码路径配置 ====================
MODEL_PATH = 'model/best_joint_model.pt'
DATA_DIR = 'CoPheeKSA'
OUTPUT_DIR = 'copheeksa_comparison'
MAPPING_FILE = 'mapping_ensp_to_epsd.csv'
KINASE_MAP_FILE = 'kinase_mapping_final.csv'
TEST_SIZE = 0.2
# ============================================================

def load_kinase_name_map(map_file):
    """加载激酶名称标准化映射表 (CoPheeKSA -> 模型名)"""
    if not os.path.exists(map_file):
        print(f"激酶映射表不存在: {map_file}")
        return {}
    df = pd.read_csv(map_file)
    kinase_map = dict(zip(df['copheeksa'], df['model']))
    print(f"激酶名称映射: {len(kinase_map)} 条")
    return kinase_map

def load_copheeksa_data(data_dir):
    positive_df = pd.read_csv(os.path.join(data_dir, "positive_KSA.csv"), index_col=0)
    negative_df = pd.read_csv(os.path.join(data_dir, "negative_KSA.csv"), index_col=0)
    print(f"正样本: {len(positive_df)}  负样本: {len(negative_df)}")
    return positive_df, negative_df

def parse_copheeksa_format(df):
    """解析 CoPheeKSA 数据格式: sites列 = ENSG|ENSP|S337|序列"""
    parsed = []
    for _, row in df.iterrows():
        parts = row['sites'].split('|')
        if len(parts) >= 4:
            site_info = parts[2]
            match = re.search(r'([STY])(\d+)', site_info)
            if match:
                parsed.append({
                    'substrate_id': parts[1].split('.')[0],
                    'site_pos': int(match.group(2)),
                    'site_aa': match.group(1),  # S, T, Y
                    'site_seq': parts[3],
                    'kinase': row['kinases'],
                })
    return parsed

def map_copheeksa_to_graph(parsed_data, graph, mapping_file=None, kinase_map=None):
    """将 CoPheeKSA 数据映射到图节点索引"""
    kinase_names = graph['kinase'].node_names
    site_names   = graph['site'].node_names
    kinase_to_idx = {n: i for i, n in enumerate(kinase_names)}
    site_to_idx   = {n: i for i, n in enumerate(site_names)}

    if kinase_map is None:
        kinase_map = {}

    ensp_pos_to_epsd = {}
    if mapping_file and os.path.exists(mapping_file):
        print(f"加载底物映射文件: {mapping_file}")
        mdf = pd.read_csv(mapping_file)
        for _, row in mdf.iterrows():
            if pd.notna(row['epsd_id']):
                key = (str(row['ensp_id']), int(row['position']))
                ensp_pos_to_epsd[key] = str(row['epsd_id'])
        print(f"底物映射条目: {len(ensp_pos_to_epsd)}")

    mapped_data, mapped_indices, kinase_miss, site_miss = [], [], 0, 0

    for idx, item in enumerate(parsed_data):
        # 激酶名称标准化
        kinase_orig = item['kinase']
        kinase = kinase_map.get(kinase_orig, kinase_orig)

        if kinase not in kinase_to_idx:
            kinase_miss += 1
            continue

        # 底物映射
        ensp_id = item['substrate_id']
        site_pos = item['site_pos']
        key = (ensp_id, site_pos)
        
        if key not in ensp_pos_to_epsd:
            site_miss += 1
            continue
        
        epsd_id = ensp_pos_to_epsd[key]
        
        # site 格式: EP0000009_S135 (带氨基酸前缀)
        site_id = f"{epsd_id}_{item['site_aa']}{site_pos}"
        if site_id not in site_to_idx:
            # 回退: 尝试纯数字格式
            site_id_alt = f"{epsd_id}_{site_pos}"
            if site_id_alt in site_to_idx:
                site_id = site_id_alt
            else:
                site_miss += 1
                continue

        item['kinase_idx'] = kinase_to_idx[kinase]
        item['site_idx'] = site_to_idx[site_id]
        mapped_data.append(item)
        mapped_indices.append(idx)

    print(f"映射统计: 总样本={len(parsed_data)} 激酶失败={kinase_miss} 底物失败={site_miss} 成功={len(mapped_data)}")
    return mapped_data, mapped_indices

def create_evaluation_dataset(positive_df, negative_df, test_size=0.2):
    pos_parsed = parse_copheeksa_format(positive_df)
    neg_parsed = parse_copheeksa_format(negative_df)
    all_data = pos_parsed + neg_parsed
    all_labels = [1]*len(pos_parsed) + [0]*len(neg_parsed)
    return train_test_split(all_data, all_labels, test_size=test_size,
                            random_state=RANDOM_SEED, stratify=all_labels)

def load_pretrained_model(model_path, device):
    print(f"加载模型: {model_path}")
    ckpt = torch.load(model_path, map_location=device, weights_only=False)

    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        state_dict = ckpt['model_state_dict']
    else:
        state_dict = ckpt

    hidden_dim = state_dict['kinase_proj.weight'].shape[0]
    combined_dim = state_dict['kinase_proj.weight'].shape[1]
    site_dim = state_dict['site_proj.weight'].shape[1]
    num_families = state_dict['family_classifier.3.weight'].shape[0]
    n2v_dim = 128
    esm_dim = combined_dim - n2v_dim

    hgt_layer_count = max(
        (int(k.split('.')[1]) + 1 for k in state_dict if k.startswith('hgt_layers.')),
        default=2
    )
    trans_layer_count = max(
        (int(k.split('.')[2]) + 1 for k in state_dict if k.startswith('transformer_encoder.layers.')),
        default=1
    )

    print(f"  hidden_dim={hidden_dim}  site_dim={site_dim}  num_families={num_families}  esm_dim={esm_dim}  n2v_dim={n2v_dim}")
    print(f"  hgt_layers={hgt_layer_count}  transformer_layers={trans_layer_count}")

    model = HGTTransformerNoTransformer(
        esm_dim=esm_dim,
        n2v_dim=n2v_dim,
        site_dim=site_dim,
        num_families=num_families,
        hidden_dim=512,
        num_heads=4,
        num_hgt_layers=2,
        num_transformer_layers=0,
        dropout=0.25,
        motif_len=motif_len,
        num_groups=int(family_group_map.size(1)),
        family_group_map=family_group_map,
    )
    model.load_state_dict(state_dict)
    model.to(device); model.eval()

    graph_path = "origin_data/joint_hetero_graph.pt"
    graph = torch.load(graph_path, map_location=device, weights_only=False) if os.path.exists(graph_path) else None
    print(f"图加载: {'成功' if graph else '失败'}")
    return model, graph

def predict_ksa(model, graph, X_data, device, batch_size=32):
    model.eval()
    if not X_data or 'kinase_idx' not in X_data[0]:
        print("数据未映射!"); return None

    with torch.no_grad():
        emb = model(graph)
        k_emb = emb['kinase']
        s_emb = emb['site']
        preds = []
        for i in range(0, len(X_data), batch_size):
            batch = X_data[i:i+batch_size]
            ki = torch.tensor([d['kinase_idx'] for d in batch], dtype=torch.long, device=device)
            si = torch.tensor([d['site_idx']    for d in batch], dtype=torch.long, device=device)
            w = model.interaction_weight
            scores = torch.sigmoid((w * k_emb[ki] * s_emb[si]).sum(-1)).cpu().numpy()
            preds.extend(scores)
            if (i // batch_size) % 20 == 0:
                print(f"  进度: {i}/{len(X_data)} ({100*i/len(X_data):.0f}%)")
    return np.array(preds)

def compute_metrics(y_true, y_pred):
    return {
        'AUROC': roc_auc_score(y_true, y_pred),
        'AUPRC (mAP)': average_precision_score(y_true, y_pred)
    }

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    device = DEVICE
    print(f"使用设备: {device}")

    # 1. 加载数据
    print("\n步骤1: 加载 CoPheeKSA 数据")
    positive_df, negative_df = load_copheeksa_data(DATA_DIR)

    # 2. 分割数据集
    print("\n步骤2: 分割训练/测试集")
    X_train, X_test, y_train, y_test = create_evaluation_dataset(
        positive_df, negative_df, TEST_SIZE
    )
    print(f"训练集: {len(X_train)}  测试集: {len(X_test)}")

    # 3. 加载模型和图
    print("\n步骤3: 加载预训练模型")
    model, graph = load_pretrained_model(MODEL_PATH, device)

    # 4. 加载激酶名称映射并映射数据
    print("\n步骤4: 映射数据到图节点")
    kinase_map = load_kinase_name_map(KINASE_MAP_FILE)
    _, train_indices = map_copheeksa_to_graph(X_train, graph, MAPPING_FILE, kinase_map)
    X_test_mapped, test_indices = map_copheeksa_to_graph(X_test, graph, MAPPING_FILE, kinase_map)

    # 5. 预测与评估
    print("\n步骤5: 评估模型")
    y_test_mapped = np.array(y_test)[test_indices]
    y_pred = predict_ksa(model, graph, X_test_mapped, device)

    if y_pred is None:
        print("预测失败!"); return

    metrics = compute_metrics(y_test_mapped, y_pred)
    print("\n评估结果:")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")

    # 6. 对比 CoPheeKSA
    print("\n步骤6: 与 CoPheeKSA 对比")
    df_compare = pd.DataFrame([
        {'Method': 'CoPheeKSA (XGBoost)', 'AUROC (Independent)': 0.78, 'AUROC (MC CV)': 0.95},
        {'Method': 'HGTTransformer (Ours)', 'AUROC (Independent)': round(metrics['AUROC'], 4),
         'AUROC (MC CV)': np.nan},
    ])
    print(df_compare.to_string(index=False))

    # 保存结果
    pd.DataFrame([metrics]).to_csv(os.path.join(OUTPUT_DIR, 'metrics.csv'), index=False)
    print(f"\n结果已保存: {OUTPUT_DIR}/metrics.csv")

    # 7. 可视化
    fig, ax = plt.subplots(figsize=(8, 5))
    methods = ['CoPheeKSA\n(XGBoost)', 'HGTTransformer\n(Ours)']
    scores = [0.78, metrics['AUROC']]
    colors = ['royalblue', 'orangered']
    bars = ax.bar(methods, scores, color=colors, width=0.4)
    for bar, s in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{s:.3f}', ha='center', va='bottom', fontsize=13)
    ax.set_ylabel('AUROC', fontsize=11)
    ax.set_ylim([0, 1.05])
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'comparison_plot.png'), dpi=500)
    print(f"图表已保存: {OUTPUT_DIR}/comparison_plot.png")

if __name__ == '__main__':
    main()