# RMBench消融与当前M5进度

## 2026-11-29T22:26:52.143394+08:00 当前结果发布

M5种子0九任务完整完成6/9项，训练完成7/9项，完整评测37/45节点。按钮已训练214轮，150轮已评46/50、成功1，200轮已评16/50、成功0；排序92轮，50轮43/50；电池250轮已评30/50、成功28，尚未评完。其余六项完整五节点结果保持。

本次按种子合并并行评测分段，保留未完成状态；未改模型、训练预算、任务规则或运行进程。第三视角视频的数字截断不能当作头相机输入缺失；四条训练样例数字可见，数字识别准确率尚未验证。两项局部改进均未实施。

[本次快照](../m5_seed0_progress_20261129_night/REPORT.md) · [失败诊断](../observe_button_failure_analysis_20261129/REPORT.md)。

## 2026年11月25日旧版消融历史快照

以下保留此前发布的旧版结果；当前M5种子0进度以本页上方快照为准。


截至北京时间 2026-11-25，九任务、四模型、三个训练种子共 108 组，已有 **7 组**完成全部五个闭环评测节点。M5 完成 **2/27 组**，分别是方块覆盖和方块归位的训练种子 0。

本轮于北京时间 **07:28:42** 正常停止。恢复时从已有训练断点和已记录评测回合接续，优先补齐 M5 的其余 **25 组**，随后继续原始扩散策略、纯 Mamba 和八槽情景记忆。

## 闭环评测节点

均为训练种子 0。同一任务各组使用同一批 50 个固定初态，每组评完五个节点后按最佳值计入正式总表。未评满节点记录已完成回合及成功数。

| 任务 | 模型 | 第 50 轮 | 第 100 轮 | 第 150 轮 | 第 200 轮 | 第 250 轮 | 完整节点 |
|---|---|---|---|---|---|---|---|
| 方块覆盖 | 纯 Mamba | [5/50（10%）](checkpoint_snapshots/cover_blocks/seed0/evaluation/mamba_only/epoch_050/summary.json) | [10/50（20%）](checkpoint_snapshots/cover_blocks/seed0/evaluation/mamba_only/epoch_100/summary.json) | [7/50（14%）](checkpoint_snapshots/cover_blocks/seed0/evaluation/mamba_only/epoch_150/summary.json) | [6/50（12%）](checkpoint_snapshots/cover_blocks/seed0/evaluation/mamba_only/epoch_200/summary.json) | [6/50（12%）](checkpoint_snapshots/cover_blocks/seed0/evaluation/mamba_only/epoch_250/summary.json) | 5/5 |
| 方块覆盖 | 八槽情景记忆 | [7/50（14%）](checkpoint_snapshots/cover_blocks/seed0/evaluation/memory_only/epoch_050/summary.json) | [9/50（18%）](checkpoint_snapshots/cover_blocks/seed0/evaluation/memory_only/epoch_100/summary.json) | [8/50（16%）](checkpoint_snapshots/cover_blocks/seed0/evaluation/memory_only/epoch_150/summary.json) | 待评 | 待评 | 3/5 |
| 方块归位 | 完整 M5 | [50/50（100%）](checkpoint_snapshots/put_back_block/seed0/evaluation/M5/epoch_050/summary.json) | [50/50（100%）](checkpoint_snapshots/put_back_block/seed0/evaluation/M5/epoch_100/summary.json) | [50/50（100%）](checkpoint_snapshots/put_back_block/seed0/evaluation/M5/epoch_150/summary.json) | [50/50（100%）](checkpoint_snapshots/put_back_block/seed0/evaluation/M5/epoch_200/summary.json) | [50/50（100%）](checkpoint_snapshots/put_back_block/seed0/evaluation/M5/epoch_250/summary.json) | 5/5 |
| 方块交换 | 完整 M5 | [48/50（96%）](checkpoint_snapshots/swap_blocks/seed0/evaluation/M5/epoch_050/summary.json) | 待评 | 待评 | 待评 | 待评 | 1/5 |
| 电池试插 | 完整 M5 | [已评 38/50，成功 14](checkpoint_snapshots/battery_try/seed0/evaluation/M5/epoch_050/summary.json) | 待评 | 待评 | 待评 | 待评 | 0/5 |
| 观察后抓取 | 原始扩散策略 | [已评 48/50，成功 1](checkpoint_snapshots/observe_and_pickup/seed0/evaluation/M0/epoch_050/summary.json) | [已评 10/50，成功 0](checkpoint_snapshots/observe_and_pickup/seed0/evaluation/M0/epoch_100/summary.json) | 待评 | 待评 | 待评 | 0/5 |

## 已保存训练断点

| 任务 | 模型 | 轮次 | 批次 | 累计训练步数 |
|---|---|---:|---:|---:|
| 方块交换 | 完整 M5 | 79 | 462 | 39,462 |
| 电池试插 | 完整 M5 | 61 | 29 | 33,209 |
| 观察后抓取 | 完整 M5 | 81 | 20 | 12,020 |
| 方块重排 | 原始扩散策略 | 174 | 23 | 60,573 |

[正式结果总表](REPORT.md) · [实验计划](task_plan.md) · [执行进度](progress.md)
