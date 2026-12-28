# Step3 核心关系文献复核（2026-12-28）

> 对象：三轮高信心结果中 `n_supported_tissue >= 3` 的核心层。结果表实际为 **22 条位点记录、13 个唯一激酶–底物关系**，不是计划旧文本中的 14 个关系。
> 证据口径：GEO 数值为 `r_prod = r_kinase × r_substrate`，13 个关系均覆盖 blood、brain、muscle，且零组冲突、组织一致性为 1。
> 文献等级：**A**＝精确位点或同一位点簇有直接实验证据；**B**＝直接底物关系成立，但精确位点、同工酶或编号仍未完全对应；**D**＝本次未找到可信直接证据。未检索到不等于证明不存在。
> GTEx：已于 2026-12-28 从 `step3_results/gtex_check.csv` 回填。blood 实际为 EBV 淋巴母细胞（当前输入不含 Whole_Blood），brain 为 13 个脑区的 r 中位数；当前输入不含 Muscle_Skeletal，故 muscle 统一记 NA。GTEx 仅为独立共表达证据，不并入 GEO 评分。

## 1. 关系级总表

| 关系、位点与 probability | GEO 证据（GSE:r_prod） | GTEx r（blood/brain/muscle） | 文献等级与复核结论 |
|---|---|---|---|
| **LATS2–CDKN1A** S146；0.630 | blood 65219:0.165；brain 71620:0.017；muscle 47881:0.234、28422:0.434 | 0.240 / 0.602 / NA | **A，精确匹配**。UV 后 Chk1 激活 LATS2，LATS2 直接磷酸化 p21 S146并促进其降解和凋亡；属于强已知关系，但实验语境是 DNA 损伤而非衰老。[PMID 23886938](https://pubmed.ncbi.nlm.nih.gov/23886938/) |
| **RPS6KA5–HMGN1** S7/S21/S25；0.934–0.955 | blood 65219:0.131；brain 71620:0.041；muscle 47881:0.347、28422:0.222 | 0.061 / −0.033 / NA | **B，底物成立、位点部分对应**。MSK1/2 是 HMG-14/HMGN1 的主要诱导激酶；PhosphoSitePlus 记录小鼠 S7（人同源 S8）的 MSK 依赖性，但候选 S7 存在编号/物种差异，S21/S25 未定位到 MSK1 特异证据。[PMID 12773393](https://pubmed.ncbi.nlm.nih.gov/12773393/)、[PhosphoSitePlus](https://www.phosphosite.org/curatedInfoAction.do?record=10296904) |
| **MAPK1–SMAD1** S187/S195/S206/S214；0.777–0.998 | blood 193141:0.067；brain 71620:0.060；muscle 38718:0.469 | −0.058 / 0.120 / NA | **A，ERK 家族精确位点簇**。ERK2 可直接磷酸化 SMAD1 linker 的 PXSP 位点，后续研究直接验证 S214；四个候选位点符合已知 ERK linker 簇，但不能据此区分 MAPK1/ERK2 与 MAPK3/ERK1。[PMID 9335504](https://pubmed.ncbi.nlm.nih.gov/9335504/)、[PMID 18045539](https://pubmed.ncbi.nlm.nih.gov/18045539/) |
| **MAPK1–CREM** S293；0.715 | blood 193141:0.051；brain 71620:0.069；muscle 38718:0.490 | 0.064 / 0.014 / NA | **D**。未找到 ERK2→CREM S293 的可信直接磷酸化证据；CREM 的 PKA/CREB 等调控不能替代该位点证据。 |
| **RPS6KA5–FOXO1** T24；0.535 | blood 65219:0.183；brain 71620:0.048；muscle 28422:0.308 | 0.482 / 0.318 / NA | **D，已知上游不匹配**。FOXO1 T24 是明确的 AKT 位点，未找到 MSK1 直接磷酸化 T24 的证据，不能用 AKT/FOXO 文献支持本候选。[PMID 38519029](https://pubmed.ncbi.nlm.nih.gov/38519029/) |
| **CDK5–AKIRIN2** S18/S21；0.514–0.522 | blood 65219:0.122；brain 71620:0.161；muscle 28422:0.180 | −0.279 / 0.566 / NA | **D**。未找到 CDK5→AKIRIN2 或 S18/S21 的可信直接证据，可作为新预测，但不能写成已知关系。 |
| **STK25–CCM2** S384；0.998 | blood 193141:0.049；brain 71620:0.123；muscle 28422:0.261 | 0.207 / 0.736 / NA | **B，直接底物成立、位点未定**。STK25 与 CCM2 互作并可磷酸化 CCM2，激酶活性参与 TrkA/CCM2 死亡信号；原文未把作用定位到 S384。[DOI 10.1074/jbc.C112.345397](https://doi.org/10.1074/jbc.C112.345397) |
| **MTOR–PSME3** S247；0.630 | blood 65219:0.136；brain 71620:0.096；muscle 28422:0.197 | 0.833 / 0.553 / NA | **D，已知上游不匹配**。PSME3/PA28γ 是 MAP3K3/MEKK3 的直接底物；S247 有功能注释，但未找到 mTOR 直接磷酸化 S247 的证据。[PMID 12650640](https://pubmed.ncbi.nlm.nih.gov/12650640/) |
| **ROCK1–VIM** S39/S72/S73；0.816–0.993 | blood 65219:0.091；brain 71620:0.089；muscle 47881:0.235 | −0.095 / 0.432 / NA | **B，家族与编号高度接近**。Rho-kinase 直接磷酸化 vimentin 的经典位点为 Ser38/Ser71，与当前人蛋白编号 S39/S72 可能相差 1；S73 及 ROCK1 同工酶特异性未被该文证明，需按序列和原始构建体核对。[PMID 9565595](https://pubmed.ncbi.nlm.nih.gov/9565595/) |
| **MAPK1–PLA2G4A** S505；0.879 | blood 193141:0.054；brain 71620:0.075；muscle 47881:0.264 | −0.068 / −0.310 / NA | **A，精确位点强证据**。经典原始研究用体外磷酸化与 S505A 突变证明 MAPK→cPLA2α S505；属于已知生化关系的再发现，ERK/p38 及同工酶贡献需按具体体系区分。[PMID 8381049](https://pubmed.ncbi.nlm.nih.gov/8381049/) |
| **MAP2K1–SNCA** S87；0.623 | blood 193141:0.043；brain 71620:0.044；muscle 25941:0.294 | 0.232 / 0.798 / NA | **D**。SNCA S87 是真实磷酸化位点，但未找到 MEK1 直接磷酸化 S87 的证据；MEK1/2 抑制剂改变 α-syn 水平属于通路效应，不能等同于直接底物关系。[PMID 10617630](https://pubmed.ncbi.nlm.nih.gov/10617630/) |
| **PRKCZ–ADARB1** S211/S216；0.999 | blood 193141:0.080；brain 71620:0.094；muscle 28422:0.190 | 0.184 / 0.825 / NA | **D**。未找到 PKCζ→ADAR2/ADARB1 S211/S216 的可信直接证据；数据库中的“激活”关系不能替代位点实验。 |
| **LATS2–AMOTL2** S159；0.999 | blood 65219:0.075；brain 71620:0.029；muscle 47881:0.245 | 0.215 / 0.127 / NA | **A，精确匹配**。LATS2 激酶活性驱动 AMOTL2 保守 HXRXXS 位点磷酸化，S159A 消除该信号；支持直接底物关系及位点归属。[PMID 24225952](https://pubmed.ncbi.nlm.nih.gov/24225952/) |

## 2. 综合判断

1. **最强主结果仍是 LATS2–CDKN1A S146**：它同时满足三组织零冲突、p53 底物、衰老核心基因和精确位点文献支持；GTEx blood/brain r=0.240/0.602 也提供同向共表达支持。其局限是已知实验语境为 UV/凋亡，本项目仍需证明衰老语境中的激酶活性与位点磷酸化变化，且当前 GTEx 未覆盖肌肉。
2. **MAPK1–SMAD1、MAPK1–PLA2G4A、LATS2–AMOTL2 也有强文献支持**，但更接近已知关系的再发现，适合作为流程有效性验证，不应包装成新机制。
3. **RPS6KA5–HMGN1、STK25–CCM2、ROCK1–VIM 只有部分对应**：可保留为次优先，但必须核对物种、蛋白序列编号、同工酶和精确位点。
4. **其余 6 个关系属于未获直接文献支持的预测**。其中 RPS6KA5–FOXO1 T24、MTOR–PSME3 S247 还有明确的其他已知上游激酶，尤其需要避免错误归因。
5. 文献命中只证明“该激酶–底物/位点在某些实验体系中可发生”，不证明衰老组织中的表达相关由该磷酸化关系造成；GTEx 共表达也只是另一层组织证据，不是磷酸化验证。
6. **GTEx 并未普遍增强核心层**：RPS6KA5–HMGN1 的 blood/brain r 仅 0.061/−0.033，MAPK1–PLA2G4A 为 −0.068/−0.310，正交支持弱或反向；MTOR–PSME3 等虽有较强共表达，也不能弥补直接位点文献缺失。共表达强弱不改变上述文献等级。

## 3. 回填与使用

- 已于 2026-12-28 完成 7.1 运行并回填总表；blood/brain 使用 `gtex_check.csv` 对应组织的聚合 r，muscle 无覆盖记 NA，不写 0。各组织校正 p 与覆盖计数可在该 CSV 复查。
- 最终正文优先报告 A 类及 B 类关系；D 类只进入待验证候选池，不作为已知机制陈述。
- 本次为定向文献复核，不是系统综述；引用均链接到 PubMed、PMC、DOI 或 PhosphoSitePlus 原始条目。
