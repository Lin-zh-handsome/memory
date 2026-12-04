# 最新进度与交接 · codex/latest

**GitHub默认分支：codex/latest（最新进度）。**

**当前状态：用户暂停。** 最新记录统一在本分支，接手请先读 [AGENT_HANDOFF.md](AGENT_HANDOFF.md)。

- [当前M5实验与结果](experiments/rmbench/m5_two_tasks_seeds12_20261201/REPORT.md)
- [本轮三份规划](experiments/rmbench/m5_two_tasks_seeds12_20261201/task_plan.md)
- [第三章总规划](experiments/rmbench/chapter3_planning/task_plan.md)
- [M5/M6/M7来源与目录映射](LATEST.json)

本分支已经整合M5、M6、M7的分支历史、代码和实验记录。M5是当前主线，M6/M7完整实现按模型分目录保留。后续进度统一提交到codex/latest。

---

# CoffeePreparation D0 — 3.2

Official MimicGen CoffeePreparation_D0 comparison: CNN Diffusion Policy (M0) and Mamba history with past-action reconstruction (M2).

See [experiment report](experiments/coffee_preparation_d0/README_results.md) for the current results and the pinned upstream revisions. The campaign stopped with 17 of 30 evaluations completed.

Adaptation, training, evaluation and reporting scripts live in implementation/. Supply the official dataset separately; no demonstrations, initial-state pickle or checkpoints are tracked.

## RMBench

最新汇报见 [RMBench 实验进度与全部检查点结果](experiments/rmbench/PROGRESS.md)。

See the [RMBench experiment results](experiments/rmbench/README.md) and [continuous Mamba implementation](implementation/rmbench/README.md).

[研究交接与下一步规划输入](experiments/rmbench/HANDOFF.md)
