# 双侧 SGD 实验结果

| 选法 | 对照 | 指标 | 相对变化或百分点差 | 95% 区间 | 胜/平/负 |
| --- | --- | --- | ---: | --- | --- |
| s1-slct-hist-linear-cos | s1-base-reft (SGD) | MASE | +0.41 | [-4.13, +4.69] | 13/0/19 |
| s1-slct-hist-linear-cos | s1-base-reft (SGD) | WQL | -0.19 | [-6.11, +5.38] | 12/0/20 |
| s1-slct-hist-linear-cos | s1-base-slct-rand (SGD) | MASE | +1.97 | [-1.00, +5.05] | 11/0/21 |
| s1-slct-hist-linear-cos | s1-base-slct-rand (SGD) | WQL | +3.52 | [-0.38, +7.60] | 9/0/23 |
| s1-slct-hist-linear-cos | s1-base-union-rand (SGD) | MASE | +4.78 | [+2.22, +7.28] | 8/0/24 |
| s1-slct-hist-linear-cos | s1-base-union-rand (SGD) | WQL | +6.89 | [+3.13, +10.50] | 6/0/26 |
| s1-slct-hist-linear-cos | AdamW 随机 | MASE | +0.62 | [-2.60, +3.97] | 17/0/15 |
| s1-slct-hist-linear-cos | AdamW 随机 | WQL | +1.43 | [-2.75, +5.85] | 17/0/15 |
| s1-slct-hist-linear-cos | 原 Adam / SGD 选法对 AdamW 随机 | MASE | +2.01 | [-1.23, +5.16] | 12/0/20 |
| s1-slct-hist-linear-cos | 原 Adam / SGD 选法对 AdamW 随机 | WQL | +3.24 | [-1.15, +7.45] | 12/0/20 |
| s1-slct-hist-linear-cos | 两协议相对各自随机的变化之差 | MASE | -0.04 | [-1.53, +1.23] | 15/0/17 |
| s1-slct-hist-linear-cos | 两协议相对各自随机的变化之差 | WQL | +0.28 | [-1.50, +1.90] | 11/0/21 |
| s1-slct-hist-rr-cos | s1-base-reft (SGD) | MASE | -2.28 | [-5.85, +0.94] | 17/0/15 |
| s1-slct-hist-rr-cos | s1-base-reft (SGD) | WQL | -4.34 | [-9.05, +0.39] | 19/0/13 |
| s1-slct-hist-rr-cos | s1-base-slct-rand (SGD) | MASE | -0.67 | [-2.05, +0.65] | 21/0/11 |
| s1-slct-hist-rr-cos | s1-base-slct-rand (SGD) | WQL | -0.79 | [-2.20, +0.67] | 20/0/12 |
| s1-slct-hist-rr-cos | s1-base-union-rand (SGD) | MASE | +2.21 | [+0.46, +3.81] | 8/0/24 |
| s1-slct-hist-rr-cos | s1-base-union-rand (SGD) | WQL | +2.62 | [+0.50, +4.79] | 8/0/24 |
| s1-slct-hist-rr-cos | AdamW 随机 | MASE | -2.07 | [-3.41, -0.80] | 24/0/8 |
| s1-slct-hist-rr-cos | AdamW 随机 | WQL | -2.91 | [-4.19, -1.63] | 28/0/4 |
| s1-slct-hist-rr-cos | 原 Adam / SGD 选法对 AdamW 随机 | MASE | -0.15 | [-1.65, +1.32] | 17/0/15 |
| s1-slct-hist-rr-cos | 原 Adam / SGD 选法对 AdamW 随机 | WQL | -0.60 | [-1.83, +0.63] | 19/0/13 |
| s1-slct-hist-rr-cos | 两协议相对各自随机的变化之差 | MASE | -0.52 | [-1.66, +0.57] | 16/0/16 |
| s1-slct-hist-rr-cos | 两协议相对各自随机的变化之差 | WQL | -0.19 | [-1.37, +0.90] | 14/0/18 |
| s1-slct-hist-block-cos-b16 | s1-base-reft (SGD) | MASE | -2.53 | [-6.54, +1.05] | 16/0/16 |
| s1-slct-hist-block-cos-b16 | s1-base-reft (SGD) | WQL | -3.51 | [-8.64, +1.61] | 15/0/17 |
| s1-slct-hist-block-cos-b16 | s1-base-slct-rand (SGD) | MASE | -1.10 | [-2.67, +0.37] | 15/0/17 |
| s1-slct-hist-block-cos-b16 | s1-base-slct-rand (SGD) | WQL | -0.08 | [-1.93, +1.82] | 13/0/19 |
| s1-slct-hist-block-cos-b16 | s1-base-union-rand (SGD) | MASE | +1.75 | [+0.20, +3.27] | 9/0/23 |
| s1-slct-hist-block-cos-b16 | s1-base-union-rand (SGD) | WQL | +3.33 | [+1.06, +6.01] | 9/0/23 |
| s1-slct-hist-block-cos-b16 | AdamW 随机 | MASE | -2.42 | [-4.33, -0.57] | 21/0/11 |
| s1-slct-hist-block-cos-b16 | AdamW 随机 | WQL | -2.17 | [-4.20, -0.03] | 23/0/9 |
| s1-slct-hist-block-cos-b16 | 原 Adam / SGD 选法对 AdamW 随机 | MASE | -0.19 | [-1.82, +1.36] | 15/0/17 |
| s1-slct-hist-block-cos-b16 | 原 Adam / SGD 选法对 AdamW 随机 | WQL | +0.88 | [-1.53, +3.72] | 15/0/17 |
| s1-slct-hist-block-cos-b16 | 两协议相对各自随机的变化之差 | MASE | -0.91 | [-2.00, +0.06] | 20/0/12 |
| s1-slct-hist-block-cos-b16 | 两协议相对各自随机的变化之差 | WQL | -0.96 | [-3.51, +0.77] | 17/0/15 |
| s1-slct-hist-block-cos-b32 | s1-base-reft (SGD) | MASE | -2.22 | [-5.97, +1.23] | 18/0/14 |
| s1-slct-hist-block-cos-b32 | s1-base-reft (SGD) | WQL | -3.39 | [-8.50, +1.80] | 17/0/15 |
| s1-slct-hist-block-cos-b32 | s1-base-slct-rand (SGD) | MASE | -0.73 | [-1.69, +0.23] | 16/0/16 |
| s1-slct-hist-block-cos-b32 | s1-base-slct-rand (SGD) | WQL | +0.01 | [-1.18, +1.32] | 17/0/15 |
| s1-slct-hist-block-cos-b32 | s1-base-union-rand (SGD) | MASE | +2.16 | [+0.85, +3.58] | 8/0/24 |
| s1-slct-hist-block-cos-b32 | s1-base-union-rand (SGD) | WQL | +3.52 | [+1.37, +6.35] | 7/0/25 |
| s1-slct-hist-block-cos-b32 | AdamW 随机 | MASE | -2.09 | [-3.33, -0.92] | 21/0/11 |
| s1-slct-hist-block-cos-b32 | AdamW 随机 | WQL | -2.08 | [-3.46, -0.65] | 22/0/10 |
| s1-slct-hist-block-cos-b32 | 原 Adam / SGD 选法对 AdamW 随机 | MASE | -0.43 | [-1.82, +0.81] | 13/0/19 |
| s1-slct-hist-block-cos-b32 | 原 Adam / SGD 选法对 AdamW 随机 | WQL | -0.17 | [-1.64, +1.19] | 14/0/18 |
| s1-slct-hist-block-cos-b32 | 两协议相对各自随机的变化之差 | MASE | -0.30 | [-1.14, +0.57] | 18/0/14 |
| s1-slct-hist-block-cos-b32 | 两协议相对各自随机的变化之差 | WQL | +0.19 | [-0.82, +1.21] | 15/0/17 |
| s1-union-hist-linear-cos | s1-base-reft (SGD) | MASE | -4.13 | [-7.78, -0.83] | 21/0/11 |
| s1-union-hist-linear-cos | s1-base-reft (SGD) | WQL | -7.00 | [-11.57, -2.79] | 20/0/12 |
| s1-union-hist-linear-cos | s1-base-slct-rand (SGD) | MASE | -2.56 | [-4.42, -0.78] | 23/0/9 |
| s1-union-hist-linear-cos | s1-base-slct-rand (SGD) | WQL | -3.35 | [-5.87, -0.95] | 22/0/10 |
| s1-union-hist-linear-cos | s1-base-union-rand (SGD) | MASE | +0.13 | [-1.08, +1.18] | 12/0/20 |
| s1-union-hist-linear-cos | s1-base-union-rand (SGD) | WQL | -0.23 | [-2.49, +1.54] | 13/0/19 |
| s1-union-hist-linear-cos | AdamW 随机 | MASE | -0.64 | [-2.08, +0.70] | 18/0/14 |
| s1-union-hist-linear-cos | AdamW 随机 | WQL | -1.50 | [-4.48, +0.67] | 17/0/15 |
| s1-union-hist-linear-cos | 原 Adam / SGD 选法对 AdamW 随机 | MASE | +0.39 | [-0.51, +1.34] | 14/0/18 |
| s1-union-hist-linear-cos | 原 Adam / SGD 选法对 AdamW 随机 | WQL | -0.38 | [-2.86, +1.39] | 15/0/17 |
| s1-union-hist-linear-cos | 两协议相对各自随机的变化之差 | MASE | -0.26 | [-1.30, +0.59] | 16/0/16 |
| s1-union-hist-linear-cos | 两协议相对各自随机的变化之差 | WQL | +0.14 | [-0.83, +1.07] | 16/0/16 |
| s1-union-hist-rr-cos | s1-base-reft (SGD) | MASE | -4.71 | [-7.96, -1.85] | 23/0/9 |
| s1-union-hist-rr-cos | s1-base-reft (SGD) | WQL | -7.28 | [-11.01, -3.61] | 22/0/10 |
| s1-union-hist-rr-cos | s1-base-slct-rand (SGD) | MASE | -3.01 | [-4.80, -1.15] | 26/0/6 |
| s1-union-hist-rr-cos | s1-base-slct-rand (SGD) | WQL | -3.41 | [-5.46, -1.03] | 27/0/5 |
| s1-union-hist-rr-cos | s1-base-union-rand (SGD) | MASE | -0.29 | [-1.77, +1.24] | 17/0/15 |
| s1-union-hist-rr-cos | s1-base-union-rand (SGD) | WQL | -0.28 | [-1.84, +1.47] | 20/0/12 |
| s1-union-hist-rr-cos | AdamW 随机 | MASE | -1.08 | [-2.63, +0.32] | 20/0/12 |
| s1-union-hist-rr-cos | AdamW 随机 | WQL | -1.73 | [-3.25, -0.31] | 22/0/10 |
| s1-union-hist-rr-cos | 原 Adam / SGD 选法对 AdamW 随机 | MASE | +0.30 | [-1.09, +1.75] | 16/0/16 |
| s1-union-hist-rr-cos | 原 Adam / SGD 选法对 AdamW 随机 | WQL | +0.27 | [-1.07, +1.70] | 15/0/17 |
| s1-union-hist-rr-cos | 两协议相对各自随机的变化之差 | MASE | -0.59 | [-1.54, +0.32] | 17/0/15 |
| s1-union-hist-rr-cos | 两协议相对各自随机的变化之差 | WQL | -0.55 | [-1.54, +0.39] | 17/0/15 |
| s1-union-hist-block-cos-b16 | s1-base-reft (SGD) | MASE | -4.69 | [-8.24, -1.47] | 22/0/10 |
| s1-union-hist-block-cos-b16 | s1-base-reft (SGD) | WQL | -7.22 | [-11.34, -3.36] | 21/0/11 |
| s1-union-hist-block-cos-b16 | s1-base-slct-rand (SGD) | MASE | -3.13 | [-4.72, -1.66] | 26/0/6 |
| s1-union-hist-block-cos-b16 | s1-base-slct-rand (SGD) | WQL | -3.57 | [-5.24, -1.85] | 26/0/6 |
| s1-union-hist-block-cos-b16 | s1-base-union-rand (SGD) | MASE | -0.44 | [-1.39, +0.34] | 14/0/18 |
| s1-union-hist-block-cos-b16 | s1-base-union-rand (SGD) | WQL | -0.44 | [-1.46, +0.56] | 16/0/16 |
| s1-union-hist-block-cos-b16 | AdamW 随机 | MASE | -1.22 | [-2.44, -0.13] | 22/0/10 |
| s1-union-hist-block-cos-b16 | AdamW 随机 | WQL | -1.80 | [-3.48, -0.36] | 21/0/11 |
| s1-union-hist-block-cos-b16 | 原 Adam / SGD 选法对 AdamW 随机 | MASE | -0.53 | [-1.42, +0.24] | 17/0/15 |
| s1-union-hist-block-cos-b16 | 原 Adam / SGD 选法对 AdamW 随机 | WQL | -1.02 | [-2.15, -0.01] | 18/0/14 |
| s1-union-hist-block-cos-b16 | 两协议相对各自随机的变化之差 | MASE | +0.10 | [-1.05, +1.09] | 14/0/18 |
| s1-union-hist-block-cos-b16 | 两协议相对各自随机的变化之差 | WQL | +0.58 | [-0.64, +1.80] | 13/0/19 |
| s1-union-hist-block-cos-b32 | s1-base-reft (SGD) | MASE | -4.57 | [-7.79, -1.53] | 24/0/8 |
| s1-union-hist-block-cos-b32 | s1-base-reft (SGD) | WQL | -7.20 | [-11.01, -3.55] | 21/0/11 |
| s1-union-hist-block-cos-b32 | s1-base-slct-rand (SGD) | MASE | -2.96 | [-4.24, -1.82] | 27/0/5 |
| s1-union-hist-block-cos-b32 | s1-base-slct-rand (SGD) | WQL | -3.44 | [-5.02, -1.96] | 23/0/9 |
| s1-union-hist-block-cos-b32 | s1-base-union-rand (SGD) | MASE | -0.23 | [-0.92, +0.38] | 15/0/17 |
| s1-union-hist-block-cos-b32 | s1-base-union-rand (SGD) | WQL | -0.31 | [-0.97, +0.29] | 15/0/17 |
| s1-union-hist-block-cos-b32 | AdamW 随机 | MASE | -1.03 | [-2.07, -0.20] | 22/0/10 |
| s1-union-hist-block-cos-b32 | AdamW 随机 | WQL | -1.68 | [-3.03, -0.62] | 22/0/10 |
| s1-union-hist-block-cos-b32 | 原 Adam / SGD 选法对 AdamW 随机 | MASE | -0.17 | [-1.02, +0.73] | 15/0/17 |
| s1-union-hist-block-cos-b32 | 原 Adam / SGD 选法对 AdamW 随机 | WQL | -0.52 | [-1.54, +0.40] | 15/0/17 |
| s1-union-hist-block-cos-b32 | 两协议相对各自随机的变化之差 | MASE | -0.06 | [-0.83, +0.69] | 14/0/18 |
| s1-union-hist-block-cos-b32 | 两协议相对各自随机的变化之差 | WQL | +0.21 | [-0.65, +1.14] | 15/0/17 |

## 选集重合

| 方法 | 任务对平均重合率 | 全任务交集窗口数 |
| --- | ---: | ---: |
| hist-linear-cos | 5.57% | 0 |
| hist-rr-cos | 8.50% | 0 |
| tst-linear-cos | 3.15% | 0 |
| tst-rr-cos | 6.50% | 0 |
| hist-block-cos-b16 | 9.17% | 0 |
| hist-block-cos-b32 | 9.63% | 0 |

## 计算资源

本次运行墙钟 10.0h。

| 阶段 | 状态 | 耗时 |
| --- | --- | ---: |
| block-diagnostics | complete | 8.0m |
| candidate-cache | complete | 2.1h |
| preflight | complete | 0.1s |
| projection-ckpt-100 | complete | 1.0h |
| projection-ckpt-500 | complete | 1.0h |
| reference-cache | complete | 0.1s |
| reference-geometry | complete | 4.4m |
| selection | complete | 38.8m |
| training-and-evaluation | complete | 7.1h |
| validate-ckpt-100 | complete | 51.8s |
| validate-ckpt-500 | complete | 44.8s |

逐单元评测与训练分别见 metrics.json 和 training/training.json。
配对原始结果见 outputs/less-lora-v0-sgd-sgd/paired.json。
几何与覆盖见 s01-grad-audit 和 followups/hist-block-diagnostics。
