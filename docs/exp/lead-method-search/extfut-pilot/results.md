# lead-method-search/extfut-pilot 实验结果

[批次设计](exp.md)。短测、标定、种子 0 与三个种子均归入本批次。

<!-- EXTFUT-PILOT START -->
种子 0 先导已完成，之后完成同八任务的三种子扩展。已评估 48/48 项，无法评分 0 项。

同任务、同种子、同选法对比实验 01 的 refT+hist-slct。相对变化取各任务百分比的等权平均，负值表示改进。胜平负按原始数值比较。筛选时间累计为有产物的任务耗时，历史求梯度与共享预检耗时单列在产物中。

| 方法 | 选法 | 已评估 | MASE 胜/平/负 | MASE 平均变化（%） | WQL 胜/平/负 | WQL 平均变化（%） | 筛选秒数 |
| --- | --- | ---: | --- | ---: | --- | ---: | ---: |
| recency | rr | 8 | 4/0/4 | +0.939 | 4/0/4 | +0.601 | 127.2 |
| recency | linear | 8 | 6/0/2 | -0.270 | 6/0/2 | -1.192 | 0.8 |
| holt | rr | 8 | 5/0/3 | +3.265 | 3/0/5 | +5.969 | 34.9 |
| holt | linear | 8 | 4/0/4 | +4.091 | 4/0/4 | +3.805 | 1.2 |
| ridge | rr | 8 | 4/0/4 | +2.274 | 3/0/5 | +4.747 | 29.9 |
| ridge | linear | 8 | 4/0/4 | +1.117 | 4/0/4 | +0.955 | 1.2 |

### 八任务配对分析

- MASE 的最低平均相对变化来自 `recency/linear`，为 -0.270%，6 胜、0 平、2 负。
- WQL 的最低平均相对变化来自 `recency/linear`，为 -1.192%，6 胜、0 平、2 负。
- 这八个任务按实验 01 历史参考与真实测试参考的差距选定，各任务先导只运行种子 0。

| 批次 | 任务 | 方法 | 选法 | 种子 | 状态 | MASE | 对照 | 变化（%） | WQL | 对照 | 变化（%） | 选数秒 | 指标文件 |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| extfut-pilot | fev/015-epf_pjm | recency | rr | 0 | 完成 | 0.46985309 | 0.41022252 | +14.536 | 0.094694136 | 0.085414973 | +10.864 | 6.9 | outputs/lead-method-search/extfut-pilot/runs/24/recency/rr/seed-0/metrics.json |
| extfut-pilot | fev/015-epf_pjm | recency | linear | 0 | 完成 | 0.50895821 | 0.39966015 | +27.348 | 0.10446025 | 0.082464169 | +26.674 | 0.1 | outputs/lead-method-search/extfut-pilot/runs/24/recency/linear/seed-0/metrics.json |
| extfut-pilot | fev/015-epf_pjm | holt | rr | 0 | 完成 | 0.51451661 | 0.41022252 | +25.424 | 0.10652744 | 0.085414973 | +24.718 | 1.0 | outputs/lead-method-search/extfut-pilot/runs/24/holt/rr/seed-0/metrics.json |
| extfut-pilot | fev/015-epf_pjm | holt | linear | 0 | 完成 | 0.50993451 | 0.39966015 | +27.592 | 0.10564257 | 0.082464169 | +28.107 | 0.1 | outputs/lead-method-search/extfut-pilot/runs/24/holt/linear/seed-0/metrics.json |
| extfut-pilot | fev/015-epf_pjm | ridge | rr | 0 | 完成 | 0.52241325 | 0.41022252 | +27.349 | 0.1080247 | 0.085414973 | +26.470 | 0.9 | outputs/lead-method-search/extfut-pilot/runs/24/ridge/rr/seed-0/metrics.json |
| extfut-pilot | fev/015-epf_pjm | ridge | linear | 0 | 完成 | 0.50712404 | 0.39966015 | +26.889 | 0.10456217 | 0.082464169 | +26.797 | 0.1 | outputs/lead-method-search/extfut-pilot/runs/24/ridge/linear/seed-0/metrics.json |
| extfut-pilot | fev/014-epf_np | recency | rr | 0 | 完成 | 1.1605476 | 1.1261283 | +3.056 | 0.067997718 | 0.064733373 | +5.043 | 6.3 | outputs/lead-method-search/extfut-pilot/runs/22/recency/rr/seed-0/metrics.json |
| extfut-pilot | fev/014-epf_np | recency | linear | 0 | 完成 | 1.1746605 | 1.2484113 | -5.908 | 0.071597029 | 0.077708653 | -7.865 | 0.1 | outputs/lead-method-search/extfut-pilot/runs/22/recency/linear/seed-0/metrics.json |
| extfut-pilot | fev/014-epf_np | holt | rr | 0 | 完成 | 1.2192043 | 1.1261283 | +8.265 | 0.076159796 | 0.064733373 | +17.652 | 1.0 | outputs/lead-method-search/extfut-pilot/runs/22/holt/rr/seed-0/metrics.json |
| extfut-pilot | fev/014-epf_np | holt | linear | 0 | 完成 | 1.2867537 | 1.2484113 | +3.071 | 0.080437758 | 0.077708653 | +3.512 | 0.1 | outputs/lead-method-search/extfut-pilot/runs/22/holt/linear/seed-0/metrics.json |
| extfut-pilot | fev/014-epf_np | ridge | rr | 0 | 完成 | 1.2021976 | 1.1261283 | +6.755 | 0.074974635 | 0.064733373 | +15.821 | 1.0 | outputs/lead-method-search/extfut-pilot/runs/22/ridge/rr/seed-0/metrics.json |
| extfut-pilot | fev/014-epf_np | ridge | linear | 0 | 完成 | 1.283283 | 1.2484113 | +2.793 | 0.078812037 | 0.077708653 | +1.420 | 0.1 | outputs/lead-method-search/extfut-pilot/runs/22/ridge/linear/seed-0/metrics.json |
| extfut-pilot | fev/011-epf_be | recency | rr | 0 | 完成 | 0.6296305 | 0.64039468 | -1.681 | 0.11345039 | 0.11658594 | -2.689 | 6.2 | outputs/lead-method-search/extfut-pilot/runs/16/recency/rr/seed-0/metrics.json |
| extfut-pilot | fev/011-epf_be | recency | linear | 0 | 完成 | 0.60558301 | 0.67463462 | -10.235 | 0.11112638 | 0.12678973 | -12.354 | 0.1 | outputs/lead-method-search/extfut-pilot/runs/16/recency/linear/seed-0/metrics.json |
| extfut-pilot | fev/011-epf_be | holt | rr | 0 | 完成 | 0.62021276 | 0.64039468 | -3.151 | 0.11398816 | 0.11658594 | -2.228 | 1.0 | outputs/lead-method-search/extfut-pilot/runs/16/holt/rr/seed-0/metrics.json |
| extfut-pilot | fev/011-epf_be | holt | linear | 0 | 完成 | 0.61445154 | 0.67463462 | -8.921 | 0.11164133 | 0.12678973 | -11.948 | 0.1 | outputs/lead-method-search/extfut-pilot/runs/16/holt/linear/seed-0/metrics.json |
| extfut-pilot | fev/011-epf_be | ridge | rr | 0 | 完成 | 0.6145859 | 0.64039468 | -4.030 | 0.11273021 | 0.11658594 | -3.307 | 1.0 | outputs/lead-method-search/extfut-pilot/runs/16/ridge/rr/seed-0/metrics.json |
| extfut-pilot | fev/011-epf_be | ridge | linear | 0 | 完成 | 0.59978912 | 0.67463462 | -11.094 | 0.10946381 | 0.12678973 | -13.665 | 0.1 | outputs/lead-method-search/extfut-pilot/runs/16/ridge/linear/seed-0/metrics.json |
| extfut-pilot | time/Coastal_T_S/20T | recency | rr | 0 | 完成 | 0.5770996 | 0.55929101 | +3.184 | 0.0039596169 | 0.0037931344 | +4.389 | 4.6 | outputs/lead-method-search/extfut-pilot/runs/13/recency/rr/seed-0/metrics.json |
| extfut-pilot | time/Coastal_T_S/20T | recency | linear | 0 | 完成 | 0.57555152 | 0.57967737 | -0.712 | 0.0040393349 | 0.0040501538 | -0.267 | 0.1 | outputs/lead-method-search/extfut-pilot/runs/13/recency/linear/seed-0/metrics.json |
| extfut-pilot | time/Coastal_T_S/20T | holt | rr | 0 | 完成 | 0.62926046 | 0.55929101 | +12.510 | 0.0044227663 | 0.0037931344 | +16.599 | 4.4 | outputs/lead-method-search/extfut-pilot/runs/13/holt/rr/seed-0/metrics.json |
| extfut-pilot | time/Coastal_T_S/20T | holt | linear | 0 | 完成 | 0.65717922 | 0.57967737 | +13.370 | 0.0047130921 | 0.0040501538 | +16.368 | 0.2 | outputs/lead-method-search/extfut-pilot/runs/13/holt/linear/seed-0/metrics.json |
| extfut-pilot | time/Coastal_T_S/20T | ridge | rr | 0 | 完成 | 0.58577543 | 0.55929101 | +4.735 | 0.0041078994 | 0.0037931344 | +8.298 | 4.8 | outputs/lead-method-search/extfut-pilot/runs/13/ridge/rr/seed-0/metrics.json |
| extfut-pilot | time/Coastal_T_S/20T | ridge | linear | 0 | 完成 | 0.60689964 | 0.57967737 | +4.696 | 0.0044199657 | 0.0040501538 | +9.131 | 0.2 | outputs/lead-method-search/extfut-pilot/runs/13/ridge/linear/seed-0/metrics.json |
| extfut-pilot | fev/012-epf_de | recency | rr | 0 | 完成 | 1.1401279 | 1.1846629 | -3.759 | 0.31102881 | 0.32442154 | -4.128 | 6.0 | outputs/lead-method-search/extfut-pilot/runs/18/recency/rr/seed-0/metrics.json |
| extfut-pilot | fev/012-epf_de | recency | linear | 0 | 完成 | 1.1074813 | 1.2335994 | -10.224 | 0.31277113 | 0.35829852 | -12.707 | 0.1 | outputs/lead-method-search/extfut-pilot/runs/18/recency/linear/seed-0/metrics.json |
| extfut-pilot | fev/012-epf_de | holt | rr | 0 | 完成 | 1.1557257 | 1.1846629 | -2.443 | 0.32720216 | 0.32442154 | +0.857 | 0.9 | outputs/lead-method-search/extfut-pilot/runs/18/holt/rr/seed-0/metrics.json |
| extfut-pilot | fev/012-epf_de | holt | linear | 0 | 完成 | 1.2095223 | 1.2335994 | -1.952 | 0.33762854 | 0.35829852 | -5.769 | 0.1 | outputs/lead-method-search/extfut-pilot/runs/18/holt/linear/seed-0/metrics.json |
| extfut-pilot | fev/012-epf_de | ridge | rr | 0 | 完成 | 1.1112701 | 1.1846629 | -6.195 | 0.31933019 | 0.32442154 | -1.569 | 1.0 | outputs/lead-method-search/extfut-pilot/runs/18/ridge/rr/seed-0/metrics.json |
| extfut-pilot | fev/012-epf_de | ridge | linear | 0 | 完成 | 1.1062199 | 1.2335994 | -10.326 | 0.31658325 | 0.35829852 | -11.643 | 0.1 | outputs/lead-method-search/extfut-pilot/runs/18/ridge/linear/seed-0/metrics.json |
| extfut-pilot | fev/008-entsoe_15T | recency | rr | 0 | 完成 | 0.44784621 | 0.45913137 | -2.458 | 0.021959107 | 0.02274189 | -3.442 | 90.0 | outputs/lead-method-search/extfut-pilot/runs/10/recency/rr/seed-0/metrics.json |
| extfut-pilot | fev/008-entsoe_15T | recency | linear | 0 | 完成 | 0.45892866 | 0.46663971 | -1.652 | 0.02244608 | 0.023025686 | -2.517 | 0.2 | outputs/lead-method-search/extfut-pilot/runs/10/recency/linear/seed-0/metrics.json |
| extfut-pilot | fev/008-entsoe_15T | holt | rr | 0 | 完成 | 0.44497103 | 0.45913137 | -3.084 | 0.021935233 | 0.02274189 | -3.547 | 23.9 | outputs/lead-method-search/extfut-pilot/runs/10/holt/rr/seed-0/metrics.json |
| extfut-pilot | fev/008-entsoe_15T | holt | linear | 0 | 完成 | 0.45052133 | 0.46663971 | -3.454 | 0.022221043 | 0.023025686 | -3.495 | 0.5 | outputs/lead-method-search/extfut-pilot/runs/10/holt/linear/seed-0/metrics.json |
| extfut-pilot | fev/008-entsoe_15T | ridge | rr | 0 | 完成 | 0.45668873 | 0.45913137 | -0.532 | 0.022836602 | 0.02274189 | +0.416 | 18.5 | outputs/lead-method-search/extfut-pilot/runs/10/ridge/rr/seed-0/metrics.json |
| extfut-pilot | fev/008-entsoe_15T | ridge | linear | 0 | 完成 | 0.44517156 | 0.46663971 | -4.601 | 0.02172547 | 0.023025686 | -5.647 | 0.5 | outputs/lead-method-search/extfut-pilot/runs/10/ridge/linear/seed-0/metrics.json |
| extfut-pilot | time/CPHL/H | recency | rr | 0 | 完成 | 1.0425626 | 1.0310588 | +1.116 | 0.24993679 | 0.24774873 | +0.883 | 1.2 | outputs/lead-method-search/extfut-pilot/runs/07/recency/rr/seed-0/metrics.json |
| extfut-pilot | time/CPHL/H | recency | linear | 0 | 完成 | 1.0104125 | 0.95510404 | +5.791 | 0.24737193 | 0.22972262 | +7.683 | 0.1 | outputs/lead-method-search/extfut-pilot/runs/07/recency/linear/seed-0/metrics.json |
| extfut-pilot | time/CPHL/H | holt | rr | 0 | 完成 | 1.0131593 | 1.0310588 | -1.736 | 0.25410044 | 0.24774873 | +2.564 | 1.7 | outputs/lead-method-search/extfut-pilot/runs/07/holt/rr/seed-0/metrics.json |
| extfut-pilot | time/CPHL/H | holt | linear | 0 | 完成 | 1.0163796 | 0.95510404 | +6.416 | 0.25041213 | 0.22972262 | +9.006 | 0.1 | outputs/lead-method-search/extfut-pilot/runs/07/holt/linear/seed-0/metrics.json |
| extfut-pilot | time/CPHL/H | ridge | rr | 0 | 完成 | 1.0316702 | 1.0310588 | +0.059 | 0.25369988 | 0.24774873 | +2.402 | 1.8 | outputs/lead-method-search/extfut-pilot/runs/07/ridge/rr/seed-0/metrics.json |
| extfut-pilot | time/CPHL/H | ridge | linear | 0 | 完成 | 1.0080422 | 0.95510404 | +5.543 | 0.24967941 | 0.22972262 | +8.687 | 0.1 | outputs/lead-method-search/extfut-pilot/runs/07/ridge/linear/seed-0/metrics.json |
| extfut-pilot | fev/013-epf_fr | recency | rr | 0 | 完成 | 0.38021702 | 0.4065876 | -6.486 | 0.064085555 | 0.068253833 | -6.107 | 6.0 | outputs/lead-method-search/extfut-pilot/runs/20/recency/rr/seed-0/metrics.json |
| extfut-pilot | fev/013-epf_fr | recency | linear | 0 | 完成 | 0.36849389 | 0.39440937 | -6.571 | 0.06247837 | 0.068045525 | -8.182 | 0.1 | outputs/lead-method-search/extfut-pilot/runs/20/recency/linear/seed-0/metrics.json |
| extfut-pilot | fev/013-epf_fr | holt | rr | 0 | 完成 | 0.36728364 | 0.4065876 | -9.667 | 0.062207548 | 0.068253833 | -8.859 | 0.9 | outputs/lead-method-search/extfut-pilot/runs/20/holt/rr/seed-0/metrics.json |
| extfut-pilot | fev/013-epf_fr | holt | linear | 0 | 完成 | 0.38101275 | 0.39440937 | -3.397 | 0.064411806 | 0.068045525 | -5.340 | 0.1 | outputs/lead-method-search/extfut-pilot/runs/20/holt/linear/seed-0/metrics.json |
| extfut-pilot | fev/013-epf_fr | ridge | rr | 0 | 完成 | 0.36612391 | 0.4065876 | -9.952 | 0.061051245 | 0.068253833 | -10.553 | 1.0 | outputs/lead-method-search/extfut-pilot/runs/20/ridge/rr/seed-0/metrics.json |
| extfut-pilot | fev/013-epf_fr | ridge | linear | 0 | 完成 | 0.37484038 | 0.39440937 | -4.962 | 0.062982935 | 0.068045525 | -7.440 | 0.1 | outputs/lead-method-search/extfut-pilot/runs/20/ridge/linear/seed-0/metrics.json |
<!-- EXTFUT-PILOT END -->

<!-- EXTFUT-PILOT-COMBINED START -->
## 八任务总表（实验 01 + extfut）

8 个先导任务对实验 01 的 13 组和 extfut 的 6 组共同排名。训练组均取种子 0，zero-shot 取原始评估值。对每项指标，先在各任务内按原始分数从低到高排名，并列取平均名次，再对 8 个任务等权平均。严格低于对照计一胜，自身对照用「—」。所有 extfut 行均将选出的外部数据与历史参考数据合并后训练。† 表示使用真实测试目标辅助选数或训练。

| 方法 | 选法 | MASE 平均排名 ↓ | MASE 胜 random | MASE 胜 zero-shot | WQL 平均排名 ↓ | WQL 胜 random | WQL 胜 zero-shot |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| testT † | — | 1.00 | 8/8 | 8/8 | 1.00 | 8/8 | 8/8 |
| tst-slct † | rr | 3.12 | 8/8 | 8/8 | 4.12 | 8/8 | 8/8 |
| refT+tst-slct † | linear | 3.75 | 8/8 | 8/8 | 3.75 | 8/8 | 8/8 |
| refT+tst-slct † | rr | 4.00 | 8/8 | 8/8 | 4.12 | 8/8 | 8/8 |
| tst-slct † | linear | 5.12 | 7/8 | 6/8 | 5.62 | 6/8 | 6/8 |
| extfut-recency | linear | 10.25 | 5/8 | 4/8 | 10.38 | 4/8 | 3/8 |
| extfut-ridge | linear | 10.75 | 4/8 | 4/8 | 11.38 | 4/8 | 3/8 |
| hist-slct | rr | 11.62 | 6/8 | 4/8 | 10.88 | 6/8 | 5/8 |
| zero-shot | — | 11.62 | 4/8 | — | 11.00 | 5/8 | — |
| random | — | 11.75 | — | 4/8 | 11.00 | — | 3/8 |
| extfut-recency | rr | 11.88 | 4/8 | 4/8 | 10.25 | 3/8 | 3/8 |
| extfut-ridge | rr | 12.12 | 3/8 | 4/8 | 13.00 | 3/8 | 3/8 |
| extfut-holt | rr | 12.38 | 3/8 | 3/8 | 13.75 | 2/8 | 3/8 |
| refT+hist-slct | rr | 12.50 | 3/8 | 4/8 | 11.75 | 2/8 | 4/8 |
| refT+hist-slct | linear | 12.50 | 4/8 | 4/8 | 12.75 | 3/8 | 4/8 |
| full | — | 12.62 | 3/8 | 4/8 | 11.50 | 2/8 | 4/8 |
| refT | — | 13.62 | 3/8 | 3/8 | 14.75 | 2/8 | 2/8 |
| extfut-holt | linear | 14.50 | 2/8 | 3/8 | 14.25 | 3/8 | 3/8 |
| hist-slct | linear | 14.88 | 3/8 | 2/8 | 14.75 | 3/8 | 2/8 |
<!-- EXTFUT-PILOT-COMBINED END -->

<!-- EXTFUT-PILOT-THREE-SEEDS START -->
## 八任务三种子扩展

已完成。已评估 144/144 组。

每个任务先对种子 0、1、2 的分数取均值，再在 19 个设置间排名。各任务等权，并列取平均名次。胜场按三种子均值严格低于对照计数。zero-shot 使用原始评估值。† 表示使用真实测试目标辅助选数或训练。

| 方法 | 选法 | MASE 平均排名 ↓ | MASE 胜随机 | MASE 胜 zero-shot | WQL 平均排名 ↓ | WQL 胜随机 | WQL 胜 zero-shot |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| testT † | — | 1.00 | 8/8 | 8/8 | 1.00 | 8/8 | 8/8 |
| tst-slct † | rr | 3.12 | 8/8 | 8/8 | 3.88 | 8/8 | 8/8 |
| refT+tst-slct † | rr | 3.62 | 8/8 | 8/8 | 4.00 | 8/8 | 8/8 |
| refT+tst-slct † | linear | 3.88 | 8/8 | 8/8 | 4.25 | 8/8 | 7/8 |
| tst-slct † | linear | 4.50 | 8/8 | 7/8 | 4.62 | 8/8 | 7/8 |
| extfut-recency | linear | 10.50 | 4/8 | 4/8 | 11.12 | 4/8 | 3/8 |
| zero-shot | — | 10.88 | 5/8 | — | 10.75 | 5/8 | — |
| extfut-recency | rr | 11.00 | 4/8 | 4/8 | 10.00 | 5/8 | 5/8 |
| extfut-ridge | linear | 11.38 | 4/8 | 4/8 | 11.50 | 4/8 | 3/8 |
| random | — | 11.62 | — | 3/8 | 11.75 | — | 3/8 |
| hist-slct | rr | 11.88 | 4/8 | 4/8 | 11.00 | 5/8 | 4/8 |
| extfut-ridge | rr | 12.38 | 4/8 | 4/8 | 12.62 | 4/8 | 3/8 |
| refT+hist-slct | rr | 12.50 | 3/8 | 3/8 | 11.25 | 4/8 | 5/8 |
| extfut-holt | rr | 12.50 | 4/8 | 3/8 | 13.62 | 3/8 | 3/8 |
| refT+hist-slct | linear | 13.38 | 3/8 | 3/8 | 13.12 | 4/8 | 3/8 |
| extfut-holt | linear | 13.38 | 4/8 | 3/8 | 13.75 | 3/8 | 3/8 |
| full | — | 13.50 | 2/8 | 1/8 | 13.38 | 1/8 | 1/8 |
| refT | — | 14.00 | 2/8 | 2/8 | 13.62 | 2/8 | 2/8 |
| hist-slct | linear | 15.00 | 2/8 | 2/8 | 14.75 | 2/8 | 2/8 |

| 任务 | 方法 | 选法 | 种子 | 状态 | MASE | WQL | 指标文件 |
| --- | --- | --- | ---: | --- | ---: | ---: | --- |
| fev/015-epf_pjm | recency | rr | 0 | 完成 | 0.46985309 | 0.094694136 | outputs/lead-method-search/extfut-pilot/runs/24/recency/rr/seed-0/metrics.json |
| fev/015-epf_pjm | recency | rr | 1 | 完成 | 0.47239858 | 0.094710083 | outputs/lead-method-search/extfut-pilot/runs/24/recency/rr/seed-1/metrics.json |
| fev/015-epf_pjm | recency | rr | 2 | 完成 | 0.43856612 | 0.088499717 | outputs/lead-method-search/extfut-pilot/runs/24/recency/rr/seed-2/metrics.json |
| fev/015-epf_pjm | recency | linear | 0 | 完成 | 0.50895821 | 0.10446025 | outputs/lead-method-search/extfut-pilot/runs/24/recency/linear/seed-0/metrics.json |
| fev/015-epf_pjm | recency | linear | 1 | 完成 | 0.5289029 | 0.10921724 | outputs/lead-method-search/extfut-pilot/runs/24/recency/linear/seed-1/metrics.json |
| fev/015-epf_pjm | recency | linear | 2 | 完成 | 0.49023569 | 0.10089778 | outputs/lead-method-search/extfut-pilot/runs/24/recency/linear/seed-2/metrics.json |
| fev/015-epf_pjm | holt | rr | 0 | 完成 | 0.51451661 | 0.10652744 | outputs/lead-method-search/extfut-pilot/runs/24/holt/rr/seed-0/metrics.json |
| fev/015-epf_pjm | holt | rr | 1 | 完成 | 0.53442111 | 0.11137102 | outputs/lead-method-search/extfut-pilot/runs/24/holt/rr/seed-1/metrics.json |
| fev/015-epf_pjm | holt | rr | 2 | 完成 | 0.50782287 | 0.10491483 | outputs/lead-method-search/extfut-pilot/runs/24/holt/rr/seed-2/metrics.json |
| fev/015-epf_pjm | holt | linear | 0 | 完成 | 0.50993451 | 0.10564257 | outputs/lead-method-search/extfut-pilot/runs/24/holt/linear/seed-0/metrics.json |
| fev/015-epf_pjm | holt | linear | 1 | 完成 | 0.54957423 | 0.11452881 | outputs/lead-method-search/extfut-pilot/runs/24/holt/linear/seed-1/metrics.json |
| fev/015-epf_pjm | holt | linear | 2 | 完成 | 0.52325274 | 0.10878526 | outputs/lead-method-search/extfut-pilot/runs/24/holt/linear/seed-2/metrics.json |
| fev/015-epf_pjm | ridge | rr | 0 | 完成 | 0.52241325 | 0.1080247 | outputs/lead-method-search/extfut-pilot/runs/24/ridge/rr/seed-0/metrics.json |
| fev/015-epf_pjm | ridge | rr | 1 | 完成 | 0.5466295 | 0.11286505 | outputs/lead-method-search/extfut-pilot/runs/24/ridge/rr/seed-1/metrics.json |
| fev/015-epf_pjm | ridge | rr | 2 | 完成 | 0.51381592 | 0.10655538 | outputs/lead-method-search/extfut-pilot/runs/24/ridge/rr/seed-2/metrics.json |
| fev/015-epf_pjm | ridge | linear | 0 | 完成 | 0.50712404 | 0.10456217 | outputs/lead-method-search/extfut-pilot/runs/24/ridge/linear/seed-0/metrics.json |
| fev/015-epf_pjm | ridge | linear | 1 | 完成 | 0.53866723 | 0.11127089 | outputs/lead-method-search/extfut-pilot/runs/24/ridge/linear/seed-1/metrics.json |
| fev/015-epf_pjm | ridge | linear | 2 | 完成 | 0.50554534 | 0.1043482 | outputs/lead-method-search/extfut-pilot/runs/24/ridge/linear/seed-2/metrics.json |
| fev/014-epf_np | recency | rr | 0 | 完成 | 1.1605476 | 0.067997718 | outputs/lead-method-search/extfut-pilot/runs/22/recency/rr/seed-0/metrics.json |
| fev/014-epf_np | recency | rr | 1 | 完成 | 1.1348482 | 0.06736619 | outputs/lead-method-search/extfut-pilot/runs/22/recency/rr/seed-1/metrics.json |
| fev/014-epf_np | recency | rr | 2 | 完成 | 1.0908836 | 0.063971807 | outputs/lead-method-search/extfut-pilot/runs/22/recency/rr/seed-2/metrics.json |
| fev/014-epf_np | recency | linear | 0 | 完成 | 1.1746605 | 0.071597029 | outputs/lead-method-search/extfut-pilot/runs/22/recency/linear/seed-0/metrics.json |
| fev/014-epf_np | recency | linear | 1 | 完成 | 1.1290636 | 0.068597991 | outputs/lead-method-search/extfut-pilot/runs/22/recency/linear/seed-1/metrics.json |
| fev/014-epf_np | recency | linear | 2 | 完成 | 1.1478789 | 0.070051312 | outputs/lead-method-search/extfut-pilot/runs/22/recency/linear/seed-2/metrics.json |
| fev/014-epf_np | holt | rr | 0 | 完成 | 1.2192043 | 0.076159796 | outputs/lead-method-search/extfut-pilot/runs/22/holt/rr/seed-0/metrics.json |
| fev/014-epf_np | holt | rr | 1 | 完成 | 1.2182423 | 0.075658784 | outputs/lead-method-search/extfut-pilot/runs/22/holt/rr/seed-1/metrics.json |
| fev/014-epf_np | holt | rr | 2 | 完成 | 1.2428264 | 0.077110793 | outputs/lead-method-search/extfut-pilot/runs/22/holt/rr/seed-2/metrics.json |
| fev/014-epf_np | holt | linear | 0 | 完成 | 1.2867537 | 0.080437758 | outputs/lead-method-search/extfut-pilot/runs/22/holt/linear/seed-0/metrics.json |
| fev/014-epf_np | holt | linear | 1 | 完成 | 1.2194815 | 0.075936346 | outputs/lead-method-search/extfut-pilot/runs/22/holt/linear/seed-1/metrics.json |
| fev/014-epf_np | holt | linear | 2 | 完成 | 1.2509622 | 0.077817745 | outputs/lead-method-search/extfut-pilot/runs/22/holt/linear/seed-2/metrics.json |
| fev/014-epf_np | ridge | rr | 0 | 完成 | 1.2021976 | 0.074974635 | outputs/lead-method-search/extfut-pilot/runs/22/ridge/rr/seed-0/metrics.json |
| fev/014-epf_np | ridge | rr | 1 | 完成 | 1.2399499 | 0.07646626 | outputs/lead-method-search/extfut-pilot/runs/22/ridge/rr/seed-1/metrics.json |
| fev/014-epf_np | ridge | rr | 2 | 完成 | 1.2070506 | 0.073421242 | outputs/lead-method-search/extfut-pilot/runs/22/ridge/rr/seed-2/metrics.json |
| fev/014-epf_np | ridge | linear | 0 | 完成 | 1.283283 | 0.078812037 | outputs/lead-method-search/extfut-pilot/runs/22/ridge/linear/seed-0/metrics.json |
| fev/014-epf_np | ridge | linear | 1 | 完成 | 1.1503151 | 0.070623243 | outputs/lead-method-search/extfut-pilot/runs/22/ridge/linear/seed-1/metrics.json |
| fev/014-epf_np | ridge | linear | 2 | 完成 | 1.1580963 | 0.070302118 | outputs/lead-method-search/extfut-pilot/runs/22/ridge/linear/seed-2/metrics.json |
| fev/011-epf_be | recency | rr | 0 | 完成 | 0.6296305 | 0.11345039 | outputs/lead-method-search/extfut-pilot/runs/16/recency/rr/seed-0/metrics.json |
| fev/011-epf_be | recency | rr | 1 | 完成 | 0.63287121 | 0.11448632 | outputs/lead-method-search/extfut-pilot/runs/16/recency/rr/seed-1/metrics.json |
| fev/011-epf_be | recency | rr | 2 | 完成 | 0.62667875 | 0.11400893 | outputs/lead-method-search/extfut-pilot/runs/16/recency/rr/seed-2/metrics.json |
| fev/011-epf_be | recency | linear | 0 | 完成 | 0.60558301 | 0.11112638 | outputs/lead-method-search/extfut-pilot/runs/16/recency/linear/seed-0/metrics.json |
| fev/011-epf_be | recency | linear | 1 | 完成 | 0.62308238 | 0.11484581 | outputs/lead-method-search/extfut-pilot/runs/16/recency/linear/seed-1/metrics.json |
| fev/011-epf_be | recency | linear | 2 | 完成 | 0.62265289 | 0.11391202 | outputs/lead-method-search/extfut-pilot/runs/16/recency/linear/seed-2/metrics.json |
| fev/011-epf_be | holt | rr | 0 | 完成 | 0.62021276 | 0.11398816 | outputs/lead-method-search/extfut-pilot/runs/16/holt/rr/seed-0/metrics.json |
| fev/011-epf_be | holt | rr | 1 | 完成 | 0.61603806 | 0.11255155 | outputs/lead-method-search/extfut-pilot/runs/16/holt/rr/seed-1/metrics.json |
| fev/011-epf_be | holt | rr | 2 | 完成 | 0.59371034 | 0.10771125 | outputs/lead-method-search/extfut-pilot/runs/16/holt/rr/seed-2/metrics.json |
| fev/011-epf_be | holt | linear | 0 | 完成 | 0.61445154 | 0.11164133 | outputs/lead-method-search/extfut-pilot/runs/16/holt/linear/seed-0/metrics.json |
| fev/011-epf_be | holt | linear | 1 | 完成 | 0.60250644 | 0.10997136 | outputs/lead-method-search/extfut-pilot/runs/16/holt/linear/seed-1/metrics.json |
| fev/011-epf_be | holt | linear | 2 | 完成 | 0.59522632 | 0.10974086 | outputs/lead-method-search/extfut-pilot/runs/16/holt/linear/seed-2/metrics.json |
| fev/011-epf_be | ridge | rr | 0 | 完成 | 0.6145859 | 0.11273021 | outputs/lead-method-search/extfut-pilot/runs/16/ridge/rr/seed-0/metrics.json |
| fev/011-epf_be | ridge | rr | 1 | 完成 | 0.60759465 | 0.11196192 | outputs/lead-method-search/extfut-pilot/runs/16/ridge/rr/seed-1/metrics.json |
| fev/011-epf_be | ridge | rr | 2 | 完成 | 0.58308336 | 0.10735242 | outputs/lead-method-search/extfut-pilot/runs/16/ridge/rr/seed-2/metrics.json |
| fev/011-epf_be | ridge | linear | 0 | 完成 | 0.59978912 | 0.10946381 | outputs/lead-method-search/extfut-pilot/runs/16/ridge/linear/seed-0/metrics.json |
| fev/011-epf_be | ridge | linear | 1 | 完成 | 0.61661373 | 0.11417286 | outputs/lead-method-search/extfut-pilot/runs/16/ridge/linear/seed-1/metrics.json |
| fev/011-epf_be | ridge | linear | 2 | 完成 | 0.62606717 | 0.11459428 | outputs/lead-method-search/extfut-pilot/runs/16/ridge/linear/seed-2/metrics.json |
| time/Coastal_T_S/20T | recency | rr | 0 | 完成 | 0.5770996 | 0.0039596169 | outputs/lead-method-search/extfut-pilot/runs/13/recency/rr/seed-0/metrics.json |
| time/Coastal_T_S/20T | recency | rr | 1 | 完成 | 0.5784052 | 0.003972408 | outputs/lead-method-search/extfut-pilot/runs/13/recency/rr/seed-1/metrics.json |
| time/Coastal_T_S/20T | recency | rr | 2 | 完成 | 0.55711642 | 0.003825073 | outputs/lead-method-search/extfut-pilot/runs/13/recency/rr/seed-2/metrics.json |
| time/Coastal_T_S/20T | recency | linear | 0 | 完成 | 0.57555152 | 0.0040393349 | outputs/lead-method-search/extfut-pilot/runs/13/recency/linear/seed-0/metrics.json |
| time/Coastal_T_S/20T | recency | linear | 1 | 完成 | 0.59991141 | 0.0042647082 | outputs/lead-method-search/extfut-pilot/runs/13/recency/linear/seed-1/metrics.json |
| time/Coastal_T_S/20T | recency | linear | 2 | 完成 | 0.59748031 | 0.0042344705 | outputs/lead-method-search/extfut-pilot/runs/13/recency/linear/seed-2/metrics.json |
| time/Coastal_T_S/20T | holt | rr | 0 | 完成 | 0.62926046 | 0.0044227663 | outputs/lead-method-search/extfut-pilot/runs/13/holt/rr/seed-0/metrics.json |
| time/Coastal_T_S/20T | holt | rr | 1 | 完成 | 0.63532104 | 0.004476852 | outputs/lead-method-search/extfut-pilot/runs/13/holt/rr/seed-1/metrics.json |
| time/Coastal_T_S/20T | holt | rr | 2 | 完成 | 0.636101 | 0.0045708097 | outputs/lead-method-search/extfut-pilot/runs/13/holt/rr/seed-2/metrics.json |
| time/Coastal_T_S/20T | holt | linear | 0 | 完成 | 0.65717922 | 0.0047130921 | outputs/lead-method-search/extfut-pilot/runs/13/holt/linear/seed-0/metrics.json |
| time/Coastal_T_S/20T | holt | linear | 1 | 完成 | 0.6472898 | 0.0046704353 | outputs/lead-method-search/extfut-pilot/runs/13/holt/linear/seed-1/metrics.json |
| time/Coastal_T_S/20T | holt | linear | 2 | 完成 | 0.67540189 | 0.0048685413 | outputs/lead-method-search/extfut-pilot/runs/13/holt/linear/seed-2/metrics.json |
| time/Coastal_T_S/20T | ridge | rr | 0 | 完成 | 0.58577543 | 0.0041078994 | outputs/lead-method-search/extfut-pilot/runs/13/ridge/rr/seed-0/metrics.json |
| time/Coastal_T_S/20T | ridge | rr | 1 | 完成 | 0.60497083 | 0.004345825 | outputs/lead-method-search/extfut-pilot/runs/13/ridge/rr/seed-1/metrics.json |
| time/Coastal_T_S/20T | ridge | rr | 2 | 完成 | 0.59644261 | 0.0042578794 | outputs/lead-method-search/extfut-pilot/runs/13/ridge/rr/seed-2/metrics.json |
| time/Coastal_T_S/20T | ridge | linear | 0 | 完成 | 0.60689964 | 0.0044199657 | outputs/lead-method-search/extfut-pilot/runs/13/ridge/linear/seed-0/metrics.json |
| time/Coastal_T_S/20T | ridge | linear | 1 | 完成 | 0.61037185 | 0.0044357205 | outputs/lead-method-search/extfut-pilot/runs/13/ridge/linear/seed-1/metrics.json |
| time/Coastal_T_S/20T | ridge | linear | 2 | 完成 | 0.59861684 | 0.0044494775 | outputs/lead-method-search/extfut-pilot/runs/13/ridge/linear/seed-2/metrics.json |
| fev/012-epf_de | recency | rr | 0 | 完成 | 1.1401279 | 0.31102881 | outputs/lead-method-search/extfut-pilot/runs/18/recency/rr/seed-0/metrics.json |
| fev/012-epf_de | recency | rr | 1 | 完成 | 1.1336442 | 0.30512068 | outputs/lead-method-search/extfut-pilot/runs/18/recency/rr/seed-1/metrics.json |
| fev/012-epf_de | recency | rr | 2 | 完成 | 1.1485253 | 0.30625031 | outputs/lead-method-search/extfut-pilot/runs/18/recency/rr/seed-2/metrics.json |
| fev/012-epf_de | recency | linear | 0 | 完成 | 1.1074813 | 0.31277113 | outputs/lead-method-search/extfut-pilot/runs/18/recency/linear/seed-0/metrics.json |
| fev/012-epf_de | recency | linear | 1 | 完成 | 1.1255152 | 0.31877636 | outputs/lead-method-search/extfut-pilot/runs/18/recency/linear/seed-1/metrics.json |
| fev/012-epf_de | recency | linear | 2 | 完成 | 1.0990762 | 0.31102085 | outputs/lead-method-search/extfut-pilot/runs/18/recency/linear/seed-2/metrics.json |
| fev/012-epf_de | holt | rr | 0 | 完成 | 1.1557257 | 0.32720216 | outputs/lead-method-search/extfut-pilot/runs/18/holt/rr/seed-0/metrics.json |
| fev/012-epf_de | holt | rr | 1 | 完成 | 1.1886482 | 0.33550188 | outputs/lead-method-search/extfut-pilot/runs/18/holt/rr/seed-1/metrics.json |
| fev/012-epf_de | holt | rr | 2 | 完成 | 1.1633826 | 0.32841661 | outputs/lead-method-search/extfut-pilot/runs/18/holt/rr/seed-2/metrics.json |
| fev/012-epf_de | holt | linear | 0 | 完成 | 1.2095223 | 0.33762854 | outputs/lead-method-search/extfut-pilot/runs/18/holt/linear/seed-0/metrics.json |
| fev/012-epf_de | holt | linear | 1 | 完成 | 1.1791244 | 0.33187869 | outputs/lead-method-search/extfut-pilot/runs/18/holt/linear/seed-1/metrics.json |
| fev/012-epf_de | holt | linear | 2 | 完成 | 1.1561199 | 0.32419915 | outputs/lead-method-search/extfut-pilot/runs/18/holt/linear/seed-2/metrics.json |
| fev/012-epf_de | ridge | rr | 0 | 完成 | 1.1112701 | 0.31933019 | outputs/lead-method-search/extfut-pilot/runs/18/ridge/rr/seed-0/metrics.json |
| fev/012-epf_de | ridge | rr | 1 | 完成 | 1.1358487 | 0.32797479 | outputs/lead-method-search/extfut-pilot/runs/18/ridge/rr/seed-1/metrics.json |
| fev/012-epf_de | ridge | rr | 2 | 完成 | 1.1113573 | 0.31634979 | outputs/lead-method-search/extfut-pilot/runs/18/ridge/rr/seed-2/metrics.json |
| fev/012-epf_de | ridge | linear | 0 | 完成 | 1.1062199 | 0.31658325 | outputs/lead-method-search/extfut-pilot/runs/18/ridge/linear/seed-0/metrics.json |
| fev/012-epf_de | ridge | linear | 1 | 完成 | 1.1266996 | 0.32249174 | outputs/lead-method-search/extfut-pilot/runs/18/ridge/linear/seed-1/metrics.json |
| fev/012-epf_de | ridge | linear | 2 | 完成 | 1.112322 | 0.31437319 | outputs/lead-method-search/extfut-pilot/runs/18/ridge/linear/seed-2/metrics.json |
| fev/008-entsoe_15T | recency | rr | 0 | 完成 | 0.44784621 | 0.021959107 | outputs/lead-method-search/extfut-pilot/runs/10/recency/rr/seed-0/metrics.json |
| fev/008-entsoe_15T | recency | rr | 1 | 完成 | 0.45913641 | 0.022942869 | outputs/lead-method-search/extfut-pilot/runs/10/recency/rr/seed-1/metrics.json |
| fev/008-entsoe_15T | recency | rr | 2 | 完成 | 0.46516619 | 0.023384565 | outputs/lead-method-search/extfut-pilot/runs/10/recency/rr/seed-2/metrics.json |
| fev/008-entsoe_15T | recency | linear | 0 | 完成 | 0.45892866 | 0.02244608 | outputs/lead-method-search/extfut-pilot/runs/10/recency/linear/seed-0/metrics.json |
| fev/008-entsoe_15T | recency | linear | 1 | 完成 | 0.45214021 | 0.02268442 | outputs/lead-method-search/extfut-pilot/runs/10/recency/linear/seed-1/metrics.json |
| fev/008-entsoe_15T | recency | linear | 2 | 完成 | 0.47972862 | 0.024216715 | outputs/lead-method-search/extfut-pilot/runs/10/recency/linear/seed-2/metrics.json |
| fev/008-entsoe_15T | holt | rr | 0 | 完成 | 0.44497103 | 0.021935233 | outputs/lead-method-search/extfut-pilot/runs/10/holt/rr/seed-0/metrics.json |
| fev/008-entsoe_15T | holt | rr | 1 | 完成 | 0.45719458 | 0.022741713 | outputs/lead-method-search/extfut-pilot/runs/10/holt/rr/seed-1/metrics.json |
| fev/008-entsoe_15T | holt | rr | 2 | 完成 | 0.46631607 | 0.023718217 | outputs/lead-method-search/extfut-pilot/runs/10/holt/rr/seed-2/metrics.json |
| fev/008-entsoe_15T | holt | linear | 0 | 完成 | 0.45052133 | 0.022221043 | outputs/lead-method-search/extfut-pilot/runs/10/holt/linear/seed-0/metrics.json |
| fev/008-entsoe_15T | holt | linear | 1 | 完成 | 0.47123472 | 0.023656355 | outputs/lead-method-search/extfut-pilot/runs/10/holt/linear/seed-1/metrics.json |
| fev/008-entsoe_15T | holt | linear | 2 | 完成 | 0.45470754 | 0.022316526 | outputs/lead-method-search/extfut-pilot/runs/10/holt/linear/seed-2/metrics.json |
| fev/008-entsoe_15T | ridge | rr | 0 | 完成 | 0.45668873 | 0.022836602 | outputs/lead-method-search/extfut-pilot/runs/10/ridge/rr/seed-0/metrics.json |
| fev/008-entsoe_15T | ridge | rr | 1 | 完成 | 0.46838685 | 0.023562056 | outputs/lead-method-search/extfut-pilot/runs/10/ridge/rr/seed-1/metrics.json |
| fev/008-entsoe_15T | ridge | rr | 2 | 完成 | 0.46722269 | 0.023459541 | outputs/lead-method-search/extfut-pilot/runs/10/ridge/rr/seed-2/metrics.json |
| fev/008-entsoe_15T | ridge | linear | 0 | 完成 | 0.44517156 | 0.02172547 | outputs/lead-method-search/extfut-pilot/runs/10/ridge/linear/seed-0/metrics.json |
| fev/008-entsoe_15T | ridge | linear | 1 | 完成 | 0.46230107 | 0.022933916 | outputs/lead-method-search/extfut-pilot/runs/10/ridge/linear/seed-1/metrics.json |
| fev/008-entsoe_15T | ridge | linear | 2 | 完成 | 0.46034925 | 0.022984658 | outputs/lead-method-search/extfut-pilot/runs/10/ridge/linear/seed-2/metrics.json |
| time/CPHL/H | recency | rr | 0 | 完成 | 1.0425626 | 0.24993679 | outputs/lead-method-search/extfut-pilot/runs/07/recency/rr/seed-0/metrics.json |
| time/CPHL/H | recency | rr | 1 | 完成 | 1.0193345 | 0.24467029 | outputs/lead-method-search/extfut-pilot/runs/07/recency/rr/seed-1/metrics.json |
| time/CPHL/H | recency | rr | 2 | 完成 | 1.0175217 | 0.24500196 | outputs/lead-method-search/extfut-pilot/runs/07/recency/rr/seed-2/metrics.json |
| time/CPHL/H | recency | linear | 0 | 完成 | 1.0104125 | 0.24737193 | outputs/lead-method-search/extfut-pilot/runs/07/recency/linear/seed-0/metrics.json |
| time/CPHL/H | recency | linear | 1 | 完成 | 1.0095151 | 0.24809125 | outputs/lead-method-search/extfut-pilot/runs/07/recency/linear/seed-1/metrics.json |
| time/CPHL/H | recency | linear | 2 | 完成 | 0.99573844 | 0.24160533 | outputs/lead-method-search/extfut-pilot/runs/07/recency/linear/seed-2/metrics.json |
| time/CPHL/H | holt | rr | 0 | 完成 | 1.0131593 | 0.25410044 | outputs/lead-method-search/extfut-pilot/runs/07/holt/rr/seed-0/metrics.json |
| time/CPHL/H | holt | rr | 1 | 完成 | 1.01276 | 0.25024478 | outputs/lead-method-search/extfut-pilot/runs/07/holt/rr/seed-1/metrics.json |
| time/CPHL/H | holt | rr | 2 | 完成 | 1.0050932 | 0.24857572 | outputs/lead-method-search/extfut-pilot/runs/07/holt/rr/seed-2/metrics.json |
| time/CPHL/H | holt | linear | 0 | 完成 | 1.0163796 | 0.25041213 | outputs/lead-method-search/extfut-pilot/runs/07/holt/linear/seed-0/metrics.json |
| time/CPHL/H | holt | linear | 1 | 完成 | 1.0342224 | 0.25828466 | outputs/lead-method-search/extfut-pilot/runs/07/holt/linear/seed-1/metrics.json |
| time/CPHL/H | holt | linear | 2 | 完成 | 0.97601036 | 0.24285429 | outputs/lead-method-search/extfut-pilot/runs/07/holt/linear/seed-2/metrics.json |
| time/CPHL/H | ridge | rr | 0 | 完成 | 1.0316702 | 0.25369988 | outputs/lead-method-search/extfut-pilot/runs/07/ridge/rr/seed-0/metrics.json |
| time/CPHL/H | ridge | rr | 1 | 完成 | 1.0352493 | 0.25231233 | outputs/lead-method-search/extfut-pilot/runs/07/ridge/rr/seed-1/metrics.json |
| time/CPHL/H | ridge | rr | 2 | 完成 | 1.0317323 | 0.25278145 | outputs/lead-method-search/extfut-pilot/runs/07/ridge/rr/seed-2/metrics.json |
| time/CPHL/H | ridge | linear | 0 | 完成 | 1.0080422 | 0.24967941 | outputs/lead-method-search/extfut-pilot/runs/07/ridge/linear/seed-0/metrics.json |
| time/CPHL/H | ridge | linear | 1 | 完成 | 1.0241796 | 0.25292218 | outputs/lead-method-search/extfut-pilot/runs/07/ridge/linear/seed-1/metrics.json |
| time/CPHL/H | ridge | linear | 2 | 完成 | 1.0018222 | 0.24744975 | outputs/lead-method-search/extfut-pilot/runs/07/ridge/linear/seed-2/metrics.json |
| fev/013-epf_fr | recency | rr | 0 | 完成 | 0.38021702 | 0.064085555 | outputs/lead-method-search/extfut-pilot/runs/20/recency/rr/seed-0/metrics.json |
| fev/013-epf_fr | recency | rr | 1 | 完成 | 0.38890191 | 0.065988308 | outputs/lead-method-search/extfut-pilot/runs/20/recency/rr/seed-1/metrics.json |
| fev/013-epf_fr | recency | rr | 2 | 完成 | 0.38926886 | 0.066220829 | outputs/lead-method-search/extfut-pilot/runs/20/recency/rr/seed-2/metrics.json |
| fev/013-epf_fr | recency | linear | 0 | 完成 | 0.36849389 | 0.06247837 | outputs/lead-method-search/extfut-pilot/runs/20/recency/linear/seed-0/metrics.json |
| fev/013-epf_fr | recency | linear | 1 | 完成 | 0.36260925 | 0.061623671 | outputs/lead-method-search/extfut-pilot/runs/20/recency/linear/seed-1/metrics.json |
| fev/013-epf_fr | recency | linear | 2 | 完成 | 0.35606162 | 0.060736651 | outputs/lead-method-search/extfut-pilot/runs/20/recency/linear/seed-2/metrics.json |
| fev/013-epf_fr | holt | rr | 0 | 完成 | 0.36728364 | 0.062207548 | outputs/lead-method-search/extfut-pilot/runs/20/holt/rr/seed-0/metrics.json |
| fev/013-epf_fr | holt | rr | 1 | 完成 | 0.37324541 | 0.063425986 | outputs/lead-method-search/extfut-pilot/runs/20/holt/rr/seed-1/metrics.json |
| fev/013-epf_fr | holt | rr | 2 | 完成 | 0.37539783 | 0.064069276 | outputs/lead-method-search/extfut-pilot/runs/20/holt/rr/seed-2/metrics.json |
| fev/013-epf_fr | holt | linear | 0 | 完成 | 0.38101275 | 0.064411806 | outputs/lead-method-search/extfut-pilot/runs/20/holt/linear/seed-0/metrics.json |
| fev/013-epf_fr | holt | linear | 1 | 完成 | 0.38453666 | 0.065544438 | outputs/lead-method-search/extfut-pilot/runs/20/holt/linear/seed-1/metrics.json |
| fev/013-epf_fr | holt | linear | 2 | 完成 | 0.38476524 | 0.06539597 | outputs/lead-method-search/extfut-pilot/runs/20/holt/linear/seed-2/metrics.json |
| fev/013-epf_fr | ridge | rr | 0 | 完成 | 0.36612391 | 0.061051245 | outputs/lead-method-search/extfut-pilot/runs/20/ridge/rr/seed-0/metrics.json |
| fev/013-epf_fr | ridge | rr | 1 | 完成 | 0.36877125 | 0.061392669 | outputs/lead-method-search/extfut-pilot/runs/20/ridge/rr/seed-1/metrics.json |
| fev/013-epf_fr | ridge | rr | 2 | 完成 | 0.36864428 | 0.061838929 | outputs/lead-method-search/extfut-pilot/runs/20/ridge/rr/seed-2/metrics.json |
| fev/013-epf_fr | ridge | linear | 0 | 完成 | 0.37484038 | 0.062982935 | outputs/lead-method-search/extfut-pilot/runs/20/ridge/linear/seed-0/metrics.json |
| fev/013-epf_fr | ridge | linear | 1 | 完成 | 0.36885274 | 0.062062378 | outputs/lead-method-search/extfut-pilot/runs/20/ridge/linear/seed-1/metrics.json |
| fev/013-epf_fr | ridge | linear | 2 | 完成 | 0.36465491 | 0.061369377 | outputs/lead-method-search/extfut-pilot/runs/20/ridge/linear/seed-2/metrics.json |
<!-- EXTFUT-PILOT-THREE-SEEDS END -->

### 三种子与同选法历史基线的配对复核

先对同任务的三个种子取均值，再计算相对同选法 refT+hist-slct 的变化，最后对 8 项任务等权平均。

| 方法 | 选法 | MASE 变化 | WQL 变化 |
| --- | --- | ---: | ---: |
| recency | rr | +0.122% | +0.280% |
| recency | linear | -1.791% | -2.145% |
| holt | rr | +3.639% | +6.742% |
| holt | linear | +2.290% | +2.609% |
| ridge | rr | +2.645% | +5.477% |
| ridge | linear | -0.692% | -0.463% |
