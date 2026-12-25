# LESS-LoRA 提交记录

在 AutoDL 的 TS-Lab-lead 检查了 32 项冻结任务的切分、窗口数量、Stage 2 A/B 折与等量历史片。开发测试验证了 Adam 更新位移与 RR 前缀补齐，两项测试通过。TIME/FEV 端到端试跑完成 30 个单元，覆盖两级缓存、三项几何审计、选数、训练及分折评测。

`less-lora-calibration` 运行标定网格。`less-lora-formal` 已提交，等待标定释放互斥锁；读取通过闸门的结果后，按热身、梯度缓存、几何审计、正式口径六单元试跑、Stage 1、Stage 2 顺序执行。启动时的校准计数见 `outputs/less-lora/submitted.json`。Stage 2 固定使用 `rr-cos + slct`。

数据盘检查显示可用 109.9 GiB，双检查点缓存约 48.8 GiB，LoRA 适配器估计上限 6.4 GiB，并预留 16 GiB 的审计和运行空间。现有检查点与梯度缓存全部保留。
