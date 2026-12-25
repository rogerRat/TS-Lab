# less-lora-v0/hist-block-cos-b128

已完成 192 个训练评测单元。全流程墙钟 1.5h。

| 训练方式 | 对照 | 指标 | 变化（95% 区间） | 胜/平/负 |
| --- | --- | --- | ---: | --- |
| s1-slct-hist-block-cos-b128 | s1-base-slct-rand | MASE | -0.40% [-2.29%, +1.38%] | 14/0/18 |
| s1-slct-hist-block-cos-b128 | s1-base-slct-rand | WQL | -0.13% [-2.31%, +2.24%] | 15/0/17 |
| s1-slct-hist-block-cos-b128 | s1-slct-hist-rr-cos | MASE | -0.11% [-1.80%, +1.41%] | 14/0/18 |
| s1-slct-hist-block-cos-b128 | s1-slct-hist-rr-cos | WQL | +0.54% [-1.29%, +2.46%] | 12/0/20 |
| s1-slct-hist-block-cos-b128 | s1-slct-hist-rr-dot | MASE | -3.03% [-4.92%, -1.14%] | 27/0/5 |
| s1-slct-hist-block-cos-b128 | s1-slct-hist-rr-dot | WQL | -2.51% [-4.67%, -0.50%] | 23/0/9 |
| s1-slct-hist-block-cos-b128 | s1-slct-hist-linear-cos | MASE | -1.72% [-4.40%, +0.85%] | 20/0/12 |
| s1-slct-hist-block-cos-b128 | s1-slct-hist-linear-cos | WQL | -1.55% [-6.39%, +5.24%] | 21/0/11 |
| s1-slct-hist-block-cos-b128 | s1-slct-hist-linear-dot | MASE | -11.28% [-14.22%, -8.44%] | 30/0/2 |
| s1-slct-hist-block-cos-b128 | s1-slct-hist-linear-dot | WQL | -11.81% [-15.17%, -8.54%] | 30/0/2 |
| s1-union-hist-block-cos-b128 | s1-base-union-rand | MASE | -0.91% [-2.02%, +0.15%] | 17/0/15 |
| s1-union-hist-block-cos-b128 | s1-base-union-rand | WQL | -1.18% [-2.27%, -0.15%] | 19/0/13 |
| s1-union-hist-block-cos-b128 | s1-union-hist-rr-cos | MASE | -1.06% [-2.36%, +0.10%] | 18/0/14 |
| s1-union-hist-block-cos-b128 | s1-union-hist-rr-cos | WQL | -1.24% [-2.52%, -0.15%] | 19/0/13 |
| s1-union-hist-block-cos-b128 | s1-union-hist-rr-dot | MASE | -1.31% [-2.62%, -0.02%] | 21/0/11 |
| s1-union-hist-block-cos-b128 | s1-union-hist-rr-dot | WQL | -1.45% [-3.05%, +0.05%] | 22/0/10 |
| s1-union-hist-block-cos-b128 | s1-union-hist-linear-cos | MASE | -1.23% [-2.54%, -0.04%] | 19/0/13 |
| s1-union-hist-block-cos-b128 | s1-union-hist-linear-cos | WQL | -0.31% [-2.57%, +2.76%] | 19/0/13 |
| s1-union-hist-block-cos-b128 | s1-union-hist-linear-dot | MASE | -2.67% [-4.57%, -1.02%] | 23/0/9 |
| s1-union-hist-block-cos-b128 | s1-union-hist-linear-dot | WQL | -2.54% [-4.29%, -0.97%] | 24/0/8 |

配对原始 JSON 位于 outputs/less-lora-v0/followups/hist-block-cos/paired-b128.json。
阶段计时和进程显存位于同目录的 b128/resources 与 b128/process-resources。
