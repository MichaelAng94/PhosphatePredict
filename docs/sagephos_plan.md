# SAGEPhos 对照：工作记录

- 日期：2026-12-09
- 状态：**代码全部完成，均未在 WSL 真跑。**
- 输入：`comparison/sagephos/`（用户另一项目带来的脚本与结果文件，旧文件已全部归档到 `archive_other_project/`）

## 已完成

| 项 | 内容 |
|---|---|
| P1 | `comparison/sagephos/compare_with_sagephos.py`：SAGEPhos 论文真实基线表 + 定稿模型 cold-kinase 对照（同位点换激酶负样本 1:1，Acc/AUROC/AUPRC/FPR，阈值用主管线 val 校准值） |
| P2 | `comparison/sagephos/train_hgt_sagephos.py`：严格 inductive 重训。一次训练三场景评估（warm / cold-kinase / cold-substrate），图/特征/模型构造/优化器全复用主管线，激酶划分复用 `edge_levels.py`，底物按 EPSD 蛋白 70/15/15 新增，早停与阈值校准在验证集（训练激酶 × 验证底物）上，负样本同位点换激酶 1:1（训练负样本每轮重采样） |
| P4 | 旧结果文件与废弃脚本归档至 `comparison/sagephos/archive_other_project/` |

## WSL 运行

```bash
# P1：定稿模型 cold-kinase 对照（约 1 分钟，内嵌 CoPheeKSA 全流程）
python3 comparison/sagephos/compare_with_sagephos.py

# P2：inductive 重训（一轮训练，输出三场景指标）
python3 comparison/sagephos/train_hgt_sagephos.py
```

- P1 输出 `comparison/sagephos/sagephos_comparison.csv`（含基线表）等，日志 `logs/compare_sagephos_*.log`
- P2 输出 `model/best_sagephos_inductive.pt` + `comparison/sagephos/sagephos_inductive_metrics.json`，日志 `logs/train_sagephos_*.log`
- P2 跑完后，把 JSON 里 warm / cold-substrate 两个场景的数字补进 P1 对照表（对应 ours 行留空处）
