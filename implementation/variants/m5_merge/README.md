# M5-Merge

M5-Merge 保留 M5 的连续 Mamba 和空间关键帧辅助监督。每 8 个观测写入一次记忆，先读取再写入，首帧独立保留。写满后合并最相似的一对相邻非保护槽。融合权重由两槽已合并的观测数决定，比较用特征在融合后重新归一化。

模型标识使用 `M5-Merge`。训练和评测沿用 `rmbench/train.py` 与 `rmbench/evaluate.py`，Python 搜索路径需包含 `implementation` 和现有 Diffusion Policy（扩散策略）依赖。实验配置显式设置 `vision.rgb_normalization=identity`、`vision.imagenet_norm=true` 和 `write_stride=8`。

方块覆盖实现检查使用 `python -m variants.m5_merge.test_contracts --protocol PROTOCOL --data PREPARED --targets ANNOTATIONS`。测试采用真实训练示范和已生成的空间关键帧目标。动作接口检查的去噪网络和采样步数使用小型测试配置。正式训练使用实验协议中的完整模型。

单任务入口为 `python -m variants.m5_merge.run_cover --root EXPERIMENT --rmbench RMBENCH`。任务目录包含 `queue.json`、`seed0/configs/protocol.json` 和原固定初态列表 `seed0/evaluation/reset_seeds.json`。在一张空闲渲染卡上训练，按已有权重并行评测。训练期间合计最多四个作业，训练结束后可运行四个评测分片。每个评测进程按原协议每批推进两个环境。
