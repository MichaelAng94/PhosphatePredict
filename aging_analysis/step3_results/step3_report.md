# Step3 衰老相关激酶-底物评分报告

- 评分对数: 39028
- supported（≥1 组双显著）: 17191
- 自磷酸化对（kinase==substrate）: 884，其中 supported≥1: 746；已隔离至 all_autophos_pairs.csv
- 高信心对（n_supported_tissue≥2 且 consistency_tissue≥0.7，排除自磷酸化）: 727
- 严格高信心（核心+中间层，n_supported≥3）: 60；长尾候选池（仅2组支持）: 667
- 组织方向冲突对（≥2组织、n_conflict>0且consistency_tissue<1）: 1971；见 conflict_pairs.csv
- 自磷酸化达到组织门槛（n_supported_tissue≥2）: 390
- 组数: 21（数据集 18 个: GSE107037, GSE136344, GSE141255, GSE1428, GSE164471, GSE182338, GSE18876, GSE193141, GSE25941, GSE28422, GSE38718, GSE47881, GSE5086, GSE58137, GSE65219, GSE674, GSE69832, GSE71620）
- p53 底物对（底物∈p53 靶集，宽口径）: 77，其中 supported≥1: 63
- 衰老核心基因集交集对（supported≥1）: 83
- 评分权重: W_MAG=1.0, W_SUP=0.5, W_CON=1.0

评分公式: total = W_MAG × tanh(Σ|r_prod|) + W_SUP × n_supported + W_CON × consistency

## Top 20 对（排除自磷酸化）

 kinase            site substrate_gene  probability  n_supported  n_supported_tissue  n_conflict  consistency  total_score
RPS6KA5  EP0014421_S146         CDKN1A     0.675939            5                   3           1         0.80     4.171456
  LATS2  EP0014421_S146         CDKN1A     0.630404            4                   3           0         1.00     3.690977
RPS6KA5   EP0007052_S21          HMGN1     0.934456            4                   3           0         1.00     3.629805
RPS6KA5    EP0007052_S7          HMGN1     0.954768            4                   3           0         1.00     3.629805
RPS6KA5   EP0007052_S25          HMGN1     0.935427            4                   3           0         1.00     3.629805
  STK25   EP0019258_S58          YWHAZ     0.970158            5                   3           4         0.20     3.462690
  LRRK2   EP0021721_S19            PTS     0.808796            4                   2           2         0.50     3.356833
 CAMK2G EP0026484_S4642           PLEC     0.514803            4                   3           1         0.75     3.326785
   PDK2  EP0007680_S232          PDHA1     0.998391            3                   1           0         1.00     3.229845
   PDK2  EP0007680_S300          PDHA1     0.998365            3                   1           0         1.00     3.229845
   PDK2  EP0007680_S293          PDHA1     0.998364            3                   1           0         1.00     3.229845
  PRKCZ  EP0014421_S160         CDKN1A     0.853377            4                   3           2         0.50     3.217126
  PRKCZ  EP0014421_S146         CDKN1A     0.539061            4                   3           2         0.50     3.217126
  MARK1  EP0008770_S575           MAPT     0.528039            3                   2           0         1.00     3.048290
  MARK1  EP0008770_S579           MAPT     0.779888            3                   2           0         1.00     3.048290
  MARK1  EP0008770_S673           MAPT     0.933916            3                   2           0         1.00     3.048290
  MARK1  EP0008770_S641           MAPT     0.997665            3                   2           0         1.00     3.048290
  MARK1  EP0008770_S622           MAPT     0.997599            3                   2           0         1.00     3.048290
  MARK1  EP0008770_S610           MAPT     0.997641            3                   2           0         1.00     3.048290
  MARK1  EP0008770_S235           MAPT     0.997252            3                   2           0         1.00     3.048290

## p53 底物对 Top 5（宽口径锚点校准）

 kinase substrate_gene  probability  n_supported  total_score
RPS6KA5         CDKN1A     0.675939            5     4.171456
  LATS2         CDKN1A     0.630404            4     3.690977
  PRKCZ         CDKN1A     0.853377            4     3.217126
  PRKCZ         CDKN1A     0.539061            4     3.217126
   PKN1         CDKN1A     0.699221            3     2.640205

## GTEx 共表达校验（§7.1，独立证据列）

- 输入行: 3384666（组织类映射 1613744，未映射 1770922）
- 高信心对 727 中 GTEx 有 r 值: 680（93.5%）
- GEO 证据组织与 GTEx 有值组织存在交集的对: 680（93.5%）
- GTEx r 分布: 中位 0.112，正值占比 64.6%
- 激酶名对齐: 规范化 0 个别名；明细见 gtex_check.csv
