# 当前交接 · M5-DGFiLM 已完成

2026-12-18，按用户提供的规格在独立变体目录实现 M5-DGFiLM，基于原版 M5 仅替换动作条件网络。M5-Merge 已由用户弃用，保留历史源码和结果。
本轮采用旧 M5 同份协议、标签与固定初态，训练种子 0，完成 250 轮和 250 个闭环回合。五节点成功率为 14%、24%、76%、78%、82%，全部完成。
原版同轮结果为 14%、20%、80%、76%、78%。新模型最佳比旧模型最佳高 2 个百分点，一个回合。单训练种子尚不能确认稳定提升。

训练 2026-12-17 22:10 完成，评测 2026-12-18 03:09 完成。全部工作进程已退出。五个权重、数据、原始日志、视频和张量留服务器。
共享卡并发使实测时延受负载影响，当前结果不能证明推理速度持平。不要据历史队列启动新实验。

- [报告](experiments/rmbench/m5_dgfilm_cover_blocks_20261215/REPORT.md)
- [结果](experiments/rmbench/m5_dgfilm_cover_blocks_20261215/RESULTS.json)
- [执行计划](experiments/rmbench/m5_dgfilm_cover_blocks_20261215/task_plan.md)
- [复现源码](implementation/variants/m5_dgfilm)

以下保留历史交接，日期及运行状态以本段为准。

---

# 当前交接 · M5-Merge

2026-12-09，第三章最终模型定为 M5-Merge。方块覆盖使用相同的 50 条示范和 50 个固定初态，
种子 0 训练 250 轮，每 50 轮评测一次。该实现的六项 CPU 检查通过，
20:06 提交到服务器的单卡队列。

- [模型实现](implementation/variants/m5_merge)
- [方块覆盖配置、计划和进度](experiments/rmbench/m5_merge_cover_blocks_20261209/README.md)
- [第三章总计划](experiments/rmbench/chapter3_planning/task_plan.md)
- [早期 M5 修订的候选补丁](experiments/rmbench/m5_code_review_fixes_20261209/candidate_changes.patch)

以下按原日期保留其他实验与代码审查的交接记录。

---

# 最新状态：所有实验停止；候选代码待用户review

2026-12-09T18:50:37.139812+08:00。观察M5-R3M训练50轮完成，评测46/50、成功1，`complete=false`；用户18:24:43要求停止，已释放登记进程。按钮与其他旧队列同样暂停，没有自动恢复授权。不要沿用下方历史运行指令启动。

[代码问题与候选修订](experiments/rmbench/m5_code_review_fixes_20261209/REPORT.md) · [观察停止结果](experiments/rmbench/m5_r3m_observe_and_pickup_50ep/RESULTS.json) · [第三章最新计划](experiments/rmbench/chapter3_planning/task_plan.md) · [网页版ChatGPT](https://chatgpt.com/)

候选涉及RGB输入约定、按当前模型/真实门控校准并保存节点阈值，以及独立R3M冻结BN方案，CPU必要检查6/6通过。冻结BN和随训练校准是机制变化，未经过闭环验证。运行源码不应用、官方环境不改，先供用户review。

---

# 最新交接 · codex/latest

## 最新运行：观察后抓取M5-R3M 50轮（2026-12-09）

用户新授权固定GPU4训练，Seed0、50轮后4进程评测原50个初态。训练已实际开始，记录见[实验报告](experiments/rmbench/m5_r3m_observe_and_pickup_50ep/REPORT.md)。训练1进程，50轮结束后4路评测，每批2环境。使用修复后identity RGB和50轮学习率预算，与旧观察M5的range/250轮训练轨迹分开解释。

按钮M5-R3M及所有其他旧队列继续停止；本次授权只限上述观察任务。

## 最新状态：用户已结束M5-R3M评测（2026-12-09 15:48）

M5-R3M停止，不再等待GPU或自动恢复。训练250轮完成；保留194/250评测回合、2/5完整节点，50/100轮均1/50，150轮48回合成功1，200轮46回合成功0，250轮未评。当前无本实验进程，剩余56回合不执行。其他旧队列继续暂停；聊天定时监测已删除。下方带日期的恢复指令为历史，不得据此启动。

## 第三章完整研究背景与实验交接（2026-12-07）

优先阅读[完整研究交接](experiments/rmbench/chapter3_handoff_20261207/CHAPTER3_RESEARCH_HANDOFF.md)和[原始记录快照](experiments/rmbench/chapter3_handoff_20261207/evidence_snapshot.json)。本次按逐回合核对：M5种子0完整8/9任务、41/45节点，电池250轮47/50已经完成；仅排序未完整。较早报告的7/9及电池未完成是历史快照。

M5-R3M训练250轮完成，20:55快照已评60/250、0/5完整节点。单卡最多四进程继续评测；用户取消的是聊天定时监测，未停止服务器评测。其他旧队列保持暂停。

## 当前执行：M5-R3M单卡四进程继续评测（2026-12-07）

用户已明确恢复**仅评测**：后台等待一张完全空闲GPU，单卡最多四个评测进程，五个检查点各50个原固定初态全部评完后释放。本轮没有时刻截止，上一轮07:30及其截止文件仅作历史；不得据此停止或恢复其他队列。

M5-R3M按按钮Seed0训练已完成250轮/107500次更新。初始已评8回合：第50/100/150/200轮各2回合、成功0/1/0/0；250轮待评。保留原8回合，只补剩余242回合，不重训。正式结果仍取五个完整节点最高，同分选较早。

- 当前运行：服务器experiments/rmbench/m5_r3m_press_button/runtime/evaluation_resume_20261207。
- 控制器PID1726727；已于11:49在GPU1启动四个评测进程，11:50确认四路真实仿真推进。状态以该目录status.json和根RESULTS.json最新时间为准。
- 独立入口implementation/variants/m5_r3m/resume_evaluation.py，训练槽0、评测槽4，固定每批2回合。
- 复用0–26、26–50两个原分片，同一检查点两分片优先，最多四槽；原图像处理、模型、阈值、官方控制与成功规则均不变。
- 其他原M5多种子、M6/M7继续暂停。聊天收尾监测356f305e已按用户要求于12月7日19:39删除；服务器评测继续，不自动重建聊天定时任务。
- 上轮截止已于07:29:50执行，权重与断点均保留；本轮已获新的继续评测授权。

[报告](experiments/rmbench/m5_r3m_press_button/REPORT.md) · [结果](experiments/rmbench/m5_r3m_press_button/STOPPED_SUMMARY.json) · [计划](experiments/rmbench/m5_r3m_press_button/task_plan.md) · [独立代码](implementation/variants/m5_r3m) · [网页版ChatGPT](https://chatgpt.com/)

以下为12月4日旧队列交接快照。

GitHub默认分支已设为codex/latest，直接打开或克隆仓库即进入本分支；原M5多种子与M6/M7继续暂停，新增实验见上。

更新日期：2026-12-04T18:10:17.221023+08:00。所有时间均为北京时间。

**旧队列状态：用户暂停；新增M5-R3M按上文授权执行。** 2026-12-02 10:22已保存断点并停止本轮训练、评测和调度；2026-12-04只合并分支和上传文档，没有启动实验。

## 一、唯一最新入口

本分支统一纳入M5两任务多种子、M6计数辅助、M7未来运动趋势辅助三个分支的历史、实验记录和源码。后续接手、提交和发布使用codex/latest。M5为当前主线；M6/M7实现按模型独立存放。

- [第三章计划](experiments/rmbench/chapter3_planning/task_plan.md)、[发现](experiments/rmbench/chapter3_planning/findings.md)、[进度](experiments/rmbench/chapter3_planning/progress.md)。
- [本轮M5计划](experiments/rmbench/m5_two_tasks_seeds12_20261201/task_plan.md)、[发现](experiments/rmbench/m5_two_tasks_seeds12_20261201/findings.md)、[进度](experiments/rmbench/m5_two_tasks_seeds12_20261201/progress.md)。
- [M5逐节点结果](experiments/rmbench/m5_two_tasks_seeds12_20261201/REPORT.md)、[机器可读结果](experiments/rmbench/m5_two_tasks_seeds12_20261201/RESULTS.json)、[独立暂停记录](experiments/rmbench/m5_two_tasks_seeds12_20261201/runtime/user_pause_result.json)。
- [M6计划及记录](experiments/rmbench/m6_progress_aux_press_button/task_plan.md)、[M6结果](experiments/rmbench/m6_progress_aux_press_button/REPORT.md)。
- [M7计划及记录](experiments/rmbench/m7_future_motion_trend/task_plan.md)、[M7结果](experiments/rmbench/m7_future_motion_trend/REPORT.md)。

## 二、当前研究与协议

当前请求是回到原M5，在press_button（按按钮）和observe_and_pickup（观察后抓取）各补训练随机种子1、2，共四组。M5保留连续Mamba历史、8槽情景记忆、四头交叉注意力和训练期R3M空间关键帧辅助。

每组使用本任务50条官方示范，从头训练250轮；第50、100、150、200、250轮使用EMA（指数移动平均）权重，在原固定50个专家有效环境初态上闭环评测。预测16步、执行8步，保留TBPTT（截断反向传播）的detach（计算图截断）。各训练种子五个完整节点取最高，同分取较早；全部三个训练种子评齐后再算最佳成绩的均值与样本标准差。这是本项目约定的五节点协议。

本轮仅改变训练随机种子。按按钮沿用其M5种子0的修正RGB identity预处理；观察后抓取沿用其原版range预处理。固定初态、阈值、数据、关键帧标签和官方控制/成功判定均保持各任务原配置。

## 三、暂停时的实际进度

| 任务 | 训练种子 | 已完成训练 | 恢复位置 | 50轮 | 100轮 | 150轮 | 200轮 | 250轮 |
|---|---|---|---|---|---|---|---|---|
| press_button | 1 | 99/250轮 | 第100轮第141批，42711步 | 已评30/50，成功0 | 待评 | 待评 | 待评 | 待评 |
| press_button | 2 | 80/250轮 | 第81轮第179批，34579步 | 待评 | 待评 | 待评 | 待评 | 待评 |
| observe_and_pickup | 1 | 250/250轮 | 训练已完成 | 0/50（0%） | 2/50（4%） | 已评2/50，成功0 | 待评 | 待评 |
| observe_and_pickup | 2 | 250/250轮 | 训练已完成 | 2/50（4%） | 待评 | 待评 | 待评 | 待评 |

目前新增完整训练组2/4，完整评测节点3/20，已评182/1000回合。四组均未完成全部五节点，因此尚无完整新增多种子汇总。训练结束与评测结束分别记录。

M6目前完成47轮，停在第48轮第25批、20235步，未产生50轮正式评测。M7按钮完成43轮、停在第44轮第313批；M7观察训练完成250轮，完整50/100轮为0/50与1/50，150/200/250轮各评44/50、成功1/1/3回合。用户随后决定回到M5，M6/M7保持暂停。

## 四、服务器与文件位置

服务器：linzhenghong@10.0.8.2。项目根目录：/home/linzhenghong/project/rmbench_m0_m3。Python环境：/home/linzhenghong/miniconda3/envs/coffee-dp/bin/python。

- 最新Git工作树：/home/linzhenghong/project/rmbench_m0_m3/source/latest。
- 当前M5实验：/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_two_tasks_seeds12_20261201。
- 暂停前实际训练代码：/home/linzhenghong/project/rmbench_m0_m3/source/m5-goal-spatial-r3m/implementation/rmbench。
- M5训练数据及R3M目标路径、种子0来源：本轮references.json和queue.json；每任务固定初态：任务目录reset_seeds.json；每组配置：任务/seedN/configs/protocol.json。
- 每组断点：任务/seedN/checkpoints/M5/latest.pt。断点包含优化器、学习率、随机状态与连续历史，后续从保存位置继续。
- RMBench环境：/home/linzhenghong/project/rmbench_m0_m3/source/RMBench。

数据集、权重、原始视频和大型张量保留服务器；本分支保存代码、配置、训练日志、逐回合结果、图表和交接记录。

## 五、代码改动与分支整合

| 模型 | 本分支源码入口 | 已整合的来源分支 |
|---|---|---|
| 当前M5 | [implementation/rmbench](implementation/rmbench) | codex/m5-two-task-seeds12 |
| M6独立实现 | [implementation/variants/m6_progress_aux](implementation/variants/m6_progress_aux) | codex/m6-progress-aux |
| M7独立实现 | [implementation/variants/m7_future_motion_trend](implementation/variants/m7_future_motion_trend) | codex/m7-future-motion |

M5近期模型和损失没有改动；调度增加已有进程接管，用于迁卡时保留未受影响的进程；记录与发布脚本统一指向最新分支。M6增加事件数量训练辅助；M7增加128步、14维未来关节/夹爪增量训练辅助。三个模型的实现各自保留，不把两类辅助头拼成一个新模型。来源提交与目录映射见LATEST.json。

## 六、接手顺序

先读本页、当前三份规划和暂停证据。用户明确恢复后，检查当时空闲GPU与真实进程；默认一张卡，总计最多两张，按最新要求调度，不能沿用旧卡号或PID。最近一次资源指令为单卡、最多四个任务。常规状态每小时检查一次。

恢复工作为：按按钮两个种子从精确断点继续到250轮，补齐所有五检查点；观察两个种子只补未完成闭环评测，保留已完成回合。分段评测沿用0–26/26–50与批大小2，成功读取官方完整判定，不修改官方时序、控制或成功规则。

最后用各训练种子的五个完整节点择优，汇总种子0/1/2。随后通过本分支的publish_m5_two_task_seeds.py发布到codex/latest。12月1日7:30的旧定时已经结束；若新一轮需要限时，使用用户新指定的绝对北京时间。

[网页版ChatGPT](https://chatgpt.com/)

## RMBench公开环境配置对齐

官方RMBench、NativeMEM、EventVLA、Chronos公开评测均使用demo_clean，本项目继续沿用。Mem4Act具体配置文件尚未公开，已单独标注证据范围。现有50回合五节点实验记录保持原协议；冻结权重、独立100初态的对外测试作为后续建议，训练仍暂停。详见[配置与来源对照](experiments/rmbench/chapter3_planning/RMBENCH_PROTOCOL_ALIGNMENT.md)。


## 2026-12-09 清理非当前第三章文件

用户要求A6旧Benchmark数据保留；已清理旧Spatial权重、HF Parquet缓存、pip缓存、早期Coffee实验数据/权重、12个闲置Conda环境等，约719GiB。RMBench项目、训练示范、全部第三章权重和结果保持；保留coffee-dp、Coffee源码、CuRobo及HF hub资源。早期Coffee实验的服务器权重和数据已按用户要求删除，历史报告仍保留。共享仿真资源随保留的Benchmark依赖保留。原评测监督进程仍在，未改资源调度或协议。完整记录：experiments/rmbench/storage_audit_20261209/CLEANUP_RESULT.md。
