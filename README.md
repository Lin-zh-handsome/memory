# 当前进度 · M5-DGFiLM 方块覆盖完成

2026-12-18，种子 0 完成 250 轮训练及五个节点各 50 个初态评测。成功数依次为 7、12、38、39、41。
最佳 82%，原版 M5 最佳 80%，相差一个回合。目前是单训练种子结果。

[完整报告](experiments/rmbench/m5_dgfilm_cover_blocks_20261215/REPORT.md) · [结果统计](experiments/rmbench/m5_dgfilm_cover_blocks_20261215/RESULTS.json) · [独立模型](implementation/variants/m5_dgfilm)

M5-DGFiLM 基于原版 M5，沿用历史图像预处理、记忆阈值和关键帧标签。M5-Merge 已由用户弃用，其源码及过程记录保留。
本轮全部作业已结束并释放显卡。历史暂停队列保持暂停。

---

# 机器人操作实验代码与记录

`codex/latest` 是唯一主分支。当前第三章模型为 **M5-Merge（加权合并情景记忆）**。

- [当前交接](AGENT_HANDOFF.md) · [第三章计划](experiments/rmbench/chapter3_planning/task_plan.md)
- [M5-Merge 源码](implementation/variants/m5_merge) · [方块覆盖协议与进度](experiments/rmbench/m5_merge_cover_blocks_20261209/README.md)
- [历史 M5 方块覆盖结果](experiments/rmbench/m5_goal_spatial_r3m/REPORT.md) · [原 M5 多种子记录](experiments/rmbench/m5_two_tasks_seeds12_20261201/REPORT.md)
- [模型与实验目录索引](LATEST.json) · [M5 代码审查与候选补丁](experiments/rmbench/m5_code_review_fixes_20261209/REPORT.md)

复现所需的实验源码、配置、过程文档和结果记录位于本分支。
处理后的数据集与模型检查点存放在实验服务器。

---

# CoffeePreparation D0 — 3.2

Official MimicGen CoffeePreparation_D0 comparison: CNN Diffusion Policy (M0) and Mamba history with past-action reconstruction (M2).

See [experiment report](experiments/coffee_preparation_d0/README_results.md) for the current results and the pinned upstream revisions. The campaign stopped with 17 of 30 evaluations completed.

Adaptation, training, evaluation and reporting scripts live in implementation/. Supply the official dataset separately; no demonstrations, initial-state pickle or checkpoints are tracked.

## RMBench

最新汇报见 [RMBench 实验进度与全部检查点结果](experiments/rmbench/PROGRESS.md)。

See the [RMBench experiment results](experiments/rmbench/README.md) and [continuous Mamba implementation](implementation/rmbench/README.md).

[研究交接与下一步规划输入](experiments/rmbench/HANDOFF.md)
