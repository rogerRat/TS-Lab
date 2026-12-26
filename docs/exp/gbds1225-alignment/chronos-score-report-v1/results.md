# gbds1225-alignment/chronos-score-report-v1

任务等权统计如下。

| 方法 | 全池均值 | Top-1% 均值 | Top-1% >0.7 | 平均 z | 与 log(Nref) 的 Spearman / Pearson |
| --- | ---: | ---: | ---: | ---: | ---: |
| max-cos | 0.15810 | 0.50998 | 15.75% | 3.999 | 0.447 / 0.392 |
| linear-cos | 0.00198 | 0.02979 | 0.00% | 3.391 | -0.145 / -0.149 |

目前测试收益的三种子配对结果如下。预测量是 Top-1% 平均余弦。

| 方法 | 指标 | 完整任务 | Spearman | Pearson |
| --- | --- | ---: | ---: | ---: |
| max-cos | loss | 26 | -0.182 | -0.051 |
| max-cos | mase | 26 | -0.007 | 0.034 |
| max-cos | wql | 26 | -0.120 | -0.002 |
| linear-cos | loss | 26 | 0.358 | 0.195 |
| linear-cos | mase | 26 | 0.229 | 0.169 |
| linear-cos | wql | 26 | 0.206 | 0.175 |

ckpt-500 十分位及 Top-1% 的任务等权平均余弦为 d1 0.0719、d10 0.3713、top 0.5260。逐任务原始统计见 `decile_alignment.csv`，效用相关性等待对应曲线。

产物 `report.json`、`histogram.csv`、`paired_gains.csv`、`decile_alignment.csv`。完整收益和效用相关性另由最终批次生成。

产物目录 `outputs/gbds1225/gbds1225-alignment/chronos-score-report-v1`。
