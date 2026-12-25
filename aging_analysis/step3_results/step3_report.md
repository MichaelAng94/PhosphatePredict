# Step3 衰老相关激酶-底物评分报告

- 评分对数: 39028
- supported（≥1 组双显著）: 17191
- 自磷酸化对（kinase==substrate）: 884，其中 supported≥1: 746；r_prod=r² 恒同向，Top 榜与高信心榜需排除后解读
- 高信心对（n_supported≥3 且 consistency≥0.7）: 273
- 组数: 21（数据集 18 个: GSE107037, GSE136344, GSE141255, GSE1428, GSE164471, GSE182338, GSE18876, GSE193141, GSE25941, GSE28422, GSE38718, GSE47881, GSE5086, GSE58137, GSE65219, GSE674, GSE69832, GSE71620）
- p53 锚点对: 0，其中 supported≥1: 0，最佳总分排位: 0/39028
- 衰老核心基因集交集对（supported≥1）: 83
- 评分权重: W_MAG=1.0, W_SUP=0.5, W_CON=1.0

评分公式: total = W_MAG × tanh(Σ|r_prod|) + W_SUP × n_supported + W_CON × consistency

## Top 20 对

kinase            site substrate_gene  probability  n_supported  n_conflict  consistency  total_score
 LRRK2  EP0041750_T826          LRRK2     0.999461            5           0          1.0     4.435147
 LRRK2 EP0041750_T1343          LRRK2     0.999469            5           0          1.0     4.435147
 LRRK2 EP0041750_T2035          LRRK2     0.999424            5           0          1.0     4.435147
 LRRK2 EP0041750_T2031          LRRK2     0.999473            5           0          1.0     4.435147
 LRRK2 EP0041750_T1969          LRRK2     0.999488            5           0          1.0     4.435147
 LRRK2 EP0041750_S1536          LRRK2     0.999442            5           0          1.0     4.435147
 LRRK2 EP0041750_S1647          LRRK2     0.999455            5           0          1.0     4.435147
 LRRK2 EP0041750_T1967          LRRK2     0.999465            5           0          1.0     4.435147
 LRRK2 EP0041750_S1853          LRRK2     0.999352            5           0          1.0     4.435147
 LRRK2 EP0041750_S1913          LRRK2     0.999473            5           0          1.0     4.435147
 LRRK2 EP0041750_T1912          LRRK2     0.999480            5           0          1.0     4.435147
 LRRK2 EP0041750_T1849          LRRK2     0.999435            5           0          1.0     4.435147
 LRRK2 EP0041750_S2032          LRRK2     0.999399            5           0          1.0     4.435147
 LRRK2 EP0041750_T1612          LRRK2     0.999449            5           0          1.0     4.435147
 LRRK2 EP0041750_T1503          LRRK2     0.999480            5           0          1.0     4.435147
 LRRK2 EP0041750_T1491          LRRK2     0.999412            5           0          1.0     4.435147
 LRRK2 EP0041750_T1470          LRRK2     0.999439            5           0          1.0     4.435147
 LRRK2 EP0041750_T1452          LRRK2     0.999429            5           0          1.0     4.435147
 LRRK2 EP0041750_T1410          LRRK2     0.999480            5           0          1.0     4.435147
 LRRK2 EP0041750_T1404          LRRK2     0.999467            5           0          1.0     4.435147