# 项目长期备忘（PhosphatePredict）

## 协作约定（用户明确提过）

- **只改代码，不运行、不验证，不自行安装任何依赖包或库。** 训练在用户的 WSL 上跑；本机没有 torch。
- **改进现有脚本，不要另起一份**；Checkpoint 和图的命名保持不变。
- **计划 / 工作记录类文档写成简洁的"工作日报"**：做了什么、待办、未验证项。不要互动式提问、不要"需要你确认"章节。
- 分析结果时不要纠结 0.02 级别的提升；单次运行噪声约 ±0.03。
- **不要再提"多 seed / 3 seed 复验"之类与随机种子有关的建议**（用户 2026-11-29 明确说不需要考虑种子问题）。
- 用户问"是不是 X 即可"这类问题时，回答是与不是（可加一句原因），不要借机改代码。
- 失败的改动用户会要求回退：回退就彻底删掉，不留开关。

## 代码事实

- 仓库换行符不统一，编辑时各文件保持原样：`graph/build_joint_graph.py` 与 `train/train_hgt_*.py` 是 CRLF，
  `data_prep/*.py`、`graph/local_build_check.py`、`train/eval_checkpoint.py`、`train/full_rank_eval.py`、docs 是 LF。
  Edit 工具会保留 CRLF；整文件 Write 后要核对。
- 划分 / 家族层面边 / 自磷酸化边的处理只在 `data_prep/edge_levels.py` 一处，训练脚本、`eval_checkpoint.py`、
  `check_dup_kinases.py` 都从这里取，不要在脚本里复制划分逻辑。
- 家族节点 `FAMILY_<家族>`：只进训练图；检索谱来源不含家族节点（取 `split['train_specific']`），相似边来源含。
- 图数据文件（`origin_data/*.pt`）不进 git；别名表、家族表、自磷酸化表、家族成员表进 git。
- 别名表由 `data_prep/build_kinase_alias_map.py` 生成（依赖 HGNC 表与 xlrd，本机用 /tmp 下的临时副本跑过）。

## 已知未修

- `train_hgt_trans.py` / `train_hgt_twin_tower.py` 里 `train_data = data.clone()` 之后 `split` 这个名字会被后面的
  循环变量覆盖；目前所有 `split[...]` 的使用都在覆盖之前，新增代码要注意。
- `train/train_hgt_twin_tower.py` 的 LR scheduler 可能仍是"只创建不 step"（2026-11-10 记录，未复核）。
