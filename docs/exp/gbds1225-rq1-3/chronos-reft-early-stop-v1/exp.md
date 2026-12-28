# gbds1225-rq1-3/chronos-reft-early-stop-v1

2026-12-28 创建并更新。启动 CST 待启动。状态 已入队。

## 目的

Q1.3-1 历史验证早停

## 方法与执行

reft_early_stop.py 按相对各轨迹安全历史截止点的目标结束位置排序，轨迹编号破同分，最后向上取整 20%、至少 16 窗留作验证。32 项种子 0，ckpt-0、1,000 步纯 SGD、LoRA 及批次按冻结配置。10/20/50/100/200/500/800/1000 步在历史留出验证原生 Loss，选择最低项，同分取最早。选定权重后才读测试并输出双域，测试不参与选步，冻结 ref 用作描述性对照。

远端 /root/TS-Lab-gbds，Chronos Conda 环境，产物 `outputs/gbds1225/gbds1225-rq1-3/chronos-reft-early-stop-v1`。
