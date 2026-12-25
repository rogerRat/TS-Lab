# LESS-LoRA RQ6 数据盘空间

按用户授权删除与 LESS-LoRA 无关的三个旧输出目录：lead-method-search/p0-union-controls、p0-temporal-nms-rr、tst-absplit-slct。删除前确认 LESS-LoRA 输出中的软链接没有指向 lead-method-search，且 GPU 无活动进程。保留 LESS-LoRA 全部已有输出和依赖的 lead-v0-gradient-alignment 资产。
Filesystem      Size  Used Avail Use% Mounted on
/dev/md0        550G  486G   65G  89% /root/autodl-tmp
