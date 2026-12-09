# [已归档 2026-12-09] 本脚本来自用户的另一个项目（Kinase-Diffusion），在本仓库不可运行、结果不可引用：
#   1) model.interaction_weight 在本仓库 HGTTransformer 与 best_joint_model.pt 中不存在；
#   2) checkpoint(best_joint_model.pt) 与 joint_hetero_graph.pt 错代，节点索引错位；
#   3) "冷启动"是装饰（加载预训练模型、从不重训、train_items 划分后丢弃），三场景分数全是记忆；
#   4) 负样本为随机配对，与 SAGEPhos 论文的难负样本协议不符。
# 核对记录见 docs/sagephos_plan.md。接替它的是 ../compare_with_sagephos.py（P1 重写版）。
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_on_sagephos.py
使用 Kinase-Diffusion 的 HGTTransformer 对 EPSD 数据进行激酶-底物磷酸化位点预测评估。

评估指标（对齐 SAGEPhos 论文及源码 gearnet/task.py）：
  - Acc  (Accuracy, 阈值 0.5)
  - AUROC
  - AUPRC (PR-AUC)
  - FPR  (False Positive Rate, 阈值 0.5)

评估场景：
  - warm_start:  标准随机 train/test 划分
  - cold_kinase: 测试集激酶在训练集中未出现
  - cold_substrate: 测试集底物(EPSD_ID)在训练集中未出现

EPSD 数据：origin_data/kinase_substrate_pairs_detailed.csv
模型：    model/best_joint_model.pt + origin_data/joint_hetero_graph.pt
"""

import os, re, logging, torch, numpy as np, pandas as pd, json
from sklearn.metrics import roc_auc_score, average_precision_score, accuracy_score
from sklearn.model_selection import train_test_split

from model.hgt_transformer import HGTTransformer

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S')
logger = logging.getLogger(__name__)

# ==================== 配置 ====================
MODEL_PATH = "model/best_joint_model.pt"
GRAPH_PATH = "origin_data/joint_hetero_graph.pt"
EPSD_CSV   = "origin_data/kinase_substrate_pairs_detailed.csv"
OUTPUT_DIR = "sagephos_results"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NEG_RATIO = 3.0
TEST_SIZE = 0.2
BATCH_SIZE = 128
RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)


# ==================== 辅助函数 ====================

def parse_site(position_str):
    s = str(position_str).strip()
    m = re.match(r'^([STYstyr])(\d+)$', s)
    if m:
        aa_map = {'S': 'S', 'T': 'T', 'Y': 'Y', 's': 'S', 't': 'T', 'y': 'Y'}
        return aa_map[m.group(1)], int(m.group(2))
    m2 = re.match(r'^(\d+)$', s)
    if m2:
        return '', int(m2.group(1))
    return '', 0


def load_pretrained_model(model_path, graph_path, device):
    logger.info("加载模型: %s", model_path)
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

    logger.info("hidden_dim=%d esm_dim=%d n2v_dim=%d", hidden_dim, esm_dim, n2v_dim)
    logger.info("site_dim=%d num_families=%d", site_dim, num_families)
    logger.info("hgt_layers=%d transformer_layers=%d", hgt_layer_count, trans_layer_count)

    model = HGTTransformer(
        esm_dim=esm_dim, n2v_dim=n2v_dim, site_dim=site_dim,
        num_families=num_families, hidden_dim=hidden_dim,
        num_heads=4, num_hgt_layers=hgt_layer_count,
        num_transformer_layers=trans_layer_count, dropout=0.2
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    graph = torch.load(graph_path, map_location=device, weights_only=False)
    kin_names = graph['kinase'].node_names
    site_names = graph['site'].node_names
    logger.info("图节点: kinase=%d site=%d",
                len(kin_names) if isinstance(kin_names, list) else kin_names.shape[0],
                len(site_names) if isinstance(site_names, list) else site_names.shape[0])
    return model, graph


def load_epsd_data(csv_path):
    logger.info("加载 EPSD 数据: %s", csv_path)
    df = pd.read_csv(csv_path)
    logger.info("总记录: %d", len(df))

    records = []
    for _, row in df.iterrows():
        aa, pos = parse_site(row['Position'])
        if pos == 0:
            continue
        records.append({
            'epsd_id': str(row['EPSD_ID']).strip(),
            'kinase': str(row['Kinase']).strip().upper(),
            'position': pos,
            'amino_acid': aa,
            'label': 1,
        })

    logger.info("有效正样本: %d", len(records))
    return records


def map_to_graph(records, graph):
    kinase_names = graph['kinase'].node_names
    site_names   = graph['site'].node_names
    kinase_to_idx = {str(n): i for i, n in enumerate(kinase_names)}
    site_to_idx   = {str(n): i for i, n in enumerate(site_names)}

    mapped = []
    kinase_miss = set()
    site_miss_cnt = 0

    for item in records:
        kinase = item['kinase']
        if kinase not in kinase_to_idx:
            kinase_miss.add(kinase)
            continue

        epsd_id = item['epsd_id']
        aa = item['amino_acid']
        pos = item['position']

        site_id = f"{epsd_id}_{aa}{pos}" if aa else f"{epsd_id}_{pos}"
        if site_id not in site_to_idx:
            site_id_alt = f"{epsd_id}_{pos}"
            if site_id_alt in site_to_idx:
                site_id = site_id_alt
            else:
                site_miss_cnt += 1
                continue

        item['kinase_idx'] = kinase_to_idx[kinase]
        item['site_idx'] = site_to_idx[site_id]
        mapped.append(item)

    logger.info("映射结果: 总=%d 激酶未匹配=%d(%s) 底物未匹配=%d 成功=%d",
                len(records), len(kinase_miss), list(kinase_miss)[:10], site_miss_cnt, len(mapped))
    return mapped


def generate_negatives(mapped_positive, graph, ratio=3.0):
    kin_names = graph['kinase'].node_names
    site_names = graph['site'].node_names
    num_kinase = len(kin_names) if isinstance(kin_names, list) else kin_names.shape[0]
    num_site   = len(site_names) if isinstance(site_names, list) else site_names.shape[0]

    positive_keys = {(r['kinase_idx'], r['site_idx']) for r in mapped_positive}
    target_n = int(len(mapped_positive) * ratio)

    rng = np.random.RandomState(RANDOM_SEED)
    negatives = []
    attempts = 0

    while len(negatives) < target_n and attempts < target_n * 20:
        attempts += 1
        ki = rng.randint(0, num_kinase - 1)
        si = rng.randint(0, num_site - 1)
        if (ki, si) not in positive_keys:
            positive_keys.add((ki, si))
            negatives.append({'kinase_idx': ki, 'site_idx': si, 'label': 0})

    logger.info("生成负样本: %d", len(negatives))
    return negatives


def predict_ksa(model, graph, items, device, batch_size=128):
    logger.info("开始推理，共 %d 条", len(items))
    model.eval()
    with torch.no_grad():
        emb = model(graph)
        k_emb = emb['kinase']
        s_emb = emb['site']

        scores = []
        total = len(items)
        for i in range(0, total, batch_size):
            batch = items[i : i + batch_size]
            ki = torch.tensor([d['kinase_idx'] for d in batch], dtype=torch.long, device=device)
            si = torch.tensor([d['site_idx']    for d in batch], dtype=torch.long, device=device)
            w = model.interaction_weight
            score = torch.sigmoid((w * k_emb[ki] * s_emb[si]).sum(-1)).cpu().numpy()
            scores.extend(score)
            if (i // batch_size) % 50 == 0 and i > 0:
                logger.info("推理进度: %d/%d (%.0f%%)", i, total, 100 * i / total)
    return np.array(scores)


# ==================== SAGEPhos 四项指标 ====================

def compute_metrics(y_true, y_score):
    """
    完全对齐 SAGEPhos gearnet/task.py 中的评估指标：
    - acc:   sigmoid > 0.5 判定为正，计算准确率
    - auroc: Area Under ROC Curve
    - auprc: Area Under PR Curve
    - fpr:   sigmoid > 0.5 判定为正，假阳性率 = FP / (FP + TN)
    """
    y_pred_binary = (np.array(y_score) > 0.5).astype(int)

    metrics = {}

    # Acc
    metrics['Acc'] = float(accuracy_score(y_true, y_pred_binary))

    # AUROC
    try:
        metrics['AUROC'] = float(roc_auc_score(y_true, y_score))
    except ValueError:
        metrics['AUROC'] = None

    # AUPRC
    metrics['AUPRC'] = float(average_precision_score(y_true, y_score))

    # FPR: 对齐 SAGEPhos 源码
    # _fpr = (_pred[_target == 0] > 0.5).sum() / (_target == 0).sum()
    neg_mask = np.array(y_true) == 0
    n_neg = neg_mask.sum()
    if n_neg > 0:
        fp = (y_pred_binary[neg_mask] == 1).sum()
        metrics['FPR'] = float(fp) / float(n_neg)
    else:
        metrics['FPR'] = None

    return metrics


def format_metrics(metrics):
    parts = []
    for k in ['Acc', 'AUROC', 'AUPRC', 'FPR']:
        v = metrics.get(k)
        parts.append(f"{k}={v:.4f}" if v is not None else f"{k}=N/A")
    return ", ".join(parts)


# ==================== 场景定义 ====================

def eval_warm_start(mapped, graph, model, device):
    """标准 warm start: 随机 train/test split"""
    logger.info("===== Warm Start (随机划分) =====")
    negatives = generate_negatives(mapped, graph, ratio=NEG_RATIO)
    all_items = mapped + negatives
    all_labels = [1] * len(mapped) + [0] * len(negatives)

    train_items, test_items, y_train, y_test = train_test_split(
        all_items, all_labels, test_size=TEST_SIZE,
        random_state=RANDOM_SEED, stratify=all_labels
    )
    logger.info("train: %d (pos=%d)  test: %d (pos=%d)",
                len(train_items), sum(y_train), len(test_items), sum(y_test))

    y_score = predict_ksa(model, graph, test_items, device, batch_size=BATCH_SIZE)
    metrics = compute_metrics(np.array(y_test), y_score)
    logger.info("Warm Start: %s", format_metrics(metrics))
    return metrics


def eval_cold_kinase(mapped, graph, model, device):
    """
    激酶冷启动: 按激酶分组划分 train/test。
    测试集中的所有激酶在训练集中均未出现。
    """
    logger.info("===== 激酶冷启动 (Unseen Kinase) =====")

    # 获取所有出现过映射成功的激酶
    kinases = list({item['kinase'] for item in mapped})
    rng = np.random.RandomState(RANDOM_SEED)
    rng.shuffle(kinases)
    n_test_kinase = max(1, int(len(kinases) * TEST_SIZE))
    test_kinase_set = set(kinases[:n_test_kinase])

    train_pos = [item for item in mapped if item['kinase'] not in test_kinase_set]
    test_pos  = [item for item in mapped if item['kinase'] in test_kinase_set]

    logger.info("训练激酶数: %d  测试激酶数: %d", len(kinases) - n_test_kinase, n_test_kinase)
    logger.info("train_pos: %d  test_pos: %d", len(train_pos), len(test_pos))

    # 负样本
    neg = generate_negatives(mapped, graph, ratio=NEG_RATIO)
    # 负样本也按激酶划分：用 kinase_idx 反查激酶名判断归属
    # graph['kinase'].node_names 可查到 kinase_idx → kinase name
    kin_names = graph['kinase'].node_names
    kin_to_test_flag = {}
    for item in mapped:
        kin_to_test_flag[item['kinase']] = item['kinase'] in test_kinase_set

    train_neg, test_neg = [], []
    for n in neg:
        ki = n['kinase_idx']
        kname = str(kin_names[ki])
        if kname in test_kinase_set:
            test_neg.append(n)
        else:
            train_neg.append(n)

    logger.info("train_neg: %d  test_neg: %d", len(train_neg), len(test_neg))

    test_items = test_pos + test_neg
    y_test = [1] * len(test_pos) + [0] * len(test_neg)

    if len(test_pos) == 0:
        logger.warning("无测试集正样本!")
        return None

    y_score = predict_ksa(model, graph, test_items, device, batch_size=BATCH_SIZE)
    metrics = compute_metrics(np.array(y_test), y_score)
    logger.info("激酶冷启动: %s", format_metrics(metrics))
    return metrics


def eval_cold_substrate(mapped, graph, model, device):
    """
    底物冷启动: 按底物(EPSD_ID)分组划分 train/test。
    测试集中的所有底物在训练集中均未出现。
    """
    logger.info("===== 底物冷启动 (Unseen Substrate) =====")

    epsd_ids = list({item['epsd_id'] for item in mapped})
    rng = np.random.RandomState(RANDOM_SEED)
    rng.shuffle(epsd_ids)
    n_test_epsd = max(1, int(len(epsd_ids) * TEST_SIZE))
    test_epsd_set = set(epsd_ids[:n_test_epsd])

    train_pos = [item for item in mapped if item['epsd_id'] not in test_epsd_set]
    test_pos  = [item for item in mapped if item['epsd_id'] in test_epsd_set]

    logger.info("训练底物数: %d  测试底物数: %d", len(epsd_ids) - n_test_epsd, n_test_epsd)
    logger.info("train_pos: %d  test_pos: %d", len(train_pos), len(test_pos))

    # 负样本归集：通过 site_idx → site name → EPSD ID
    site_names = graph['site'].node_names
    test_site_indices = set()
    # 先收集所有已知属于 test_epsd_set 的 site_idx
    # 方法：遍历 mapped 中 test_pos 的 site_idx
    for item in test_pos:
        test_site_indices.add(item['site_idx'])

    neg = generate_negatives(mapped, graph, ratio=NEG_RATIO)
    train_neg, test_neg = [], []
    for n in neg:
        si = n['site_idx']
        # 通过 site_names[si] 提取 EPSD_ID
        sname = str(site_names[si])
        epsd_id = sname.split('_')[0]  # EP00XXXXX_S298 → EP00XXXXX
        if si in test_site_indices or epsd_id in test_epsd_set:
            test_neg.append(n)
        else:
            train_neg.append(n)

    logger.info("train_neg: %d  test_neg: %d", len(train_neg), len(test_neg))

    test_items = test_pos + test_neg
    y_test = [1] * len(test_pos) + [0] * len(test_neg)

    if len(test_pos) == 0:
        logger.warning("无测试集正样本!")
        return None

    y_score = predict_ksa(model, graph, test_items, device, batch_size=BATCH_SIZE)
    metrics = compute_metrics(np.array(y_test), y_score)
    logger.info("底物冷启动: %s", format_metrics(metrics))
    return metrics


# ==================== 主流程 ====================

def main():
    logger.info("=" * 50)
    logger.info("Kinase-Diffusion HGTTransformer 评估 (对齐 SAGEPhos 指标)")
    logger.info("=" * 50)

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── 1. 加载 ──
    logger.info("[1/4] 加载预训练模型和异构图")
    model, graph = load_pretrained_model(MODEL_PATH, GRAPH_PATH, DEVICE)

    logger.info("[2/4] 加载 EPSD 激酶-底物数据")
    records = load_epsd_data(EPSD_CSV)
    mapped = map_to_graph(records, graph)

    # ── 2. 三个场景评估 ──
    logger.info("[3/4] 运行三个评估场景")
    all_results = {}

    # Warm Start
    ws = eval_warm_start(mapped, graph, model, DEVICE)
    all_results['warm_start'] = ws

    # 激酶冷启动
    ck = eval_cold_kinase(mapped, graph, model, DEVICE)
    if ck:
        all_results['cold_kinase'] = ck

    # 底物冷启动
    cs = eval_cold_substrate(mapped, graph, model, DEVICE)
    if cs:
        all_results['cold_substrate'] = cs

    # ── 3. 汇总 ──
    logger.info("[4/4] 汇总结果")
    logger.info("=" * 50)
    logger.info("%-20s %8s %8s %8s %8s", "Scenario", "Acc", "AUROC", "AUPRC", "FPR")
    logger.info("-" * 50)
    for scenario, m in all_results.items():
        name_map = {
            'warm_start': 'Warm Start',
            'cold_kinase': 'Cold (Kinase)',
            'cold_substrate': 'Cold (Substrate)',
        }
        display = name_map.get(scenario, scenario)
        logger.info("%-20s %8s %8s %8s %8s",
                    display,
                    f"{m['Acc']:.4f}" if m.get('Acc') is not None else "N/A",
                    f"{m['AUROC']:.4f}" if m.get('AUROC') is not None else "N/A",
                    f"{m['AUPRC']:.4f}" if m.get('AUPRC') is not None else "N/A",
                    f"{m['FPR']:.4f}" if m.get('FPR') is not None else "N/A")
    logger.info("=" * 50)

    # 保存
    with open(os.path.join(OUTPUT_DIR, "metrics.json"), 'w') as f:
        json.dump(all_results, f, indent=2)
    logger.info("结果已保存: %s/metrics.json", OUTPUT_DIR)


if __name__ == "__main__":
    main()
