# RMBench公开评测环境配置对齐

更新：2026-12-04T23:09:50.955302+08:00。

## 结论与执行约定

继续使用demo_clean。该配置与RMBench官方说明及已核对的NativeMEM、EventVLA、Chronos公开评测入口一致。训练中覆盖了左右等离散任务情形，不意味着demo_clean不适合用来报告RMBench结果；这影响的是泛化主张的范围。

当前训练、评测和自动调度保持用户暂停。本次只核查公开材料与现有配置，没有修改训练模型、既有评测队列或官方环境规则。

## 已核对的第一方证据

| 来源 | 直接依据 | 能确认的内容 |
|---|---|---|
| RMBench官方 | README的Download Data部分明确写始终使用demo_clean | 官方常规数据/任务设置为demo_clean |
| NativeMEM | 官方训练仓库链接到Ziyeeee/NativeMEM-RMBench；该仓库README为RMBench任务明确给出demo_clean服务器/客户端评测命令 | 原RMBench任务评测使用demo_clean |
| EventVLA | EventVLA/examples/RMBench/eval_batch/run_batch_eval.sh中TASK_CONFIG默认demo_clean，并传入评测入口 | 九任务批评测默认demo_clean |
| Chronos | README给出bash eval.sh cover_blocks demo_clean Chronos 42 0 | 其公开RMBench评测示例使用demo_clean |
| Mem4Act | 论文附录B.3第17页写官方每任务50示范、九任务联合训练、每任务100个独立初始化回合 | 原文没有出现demo_clean字样；公开仓库当前仅项目页面和素材，未发布可核查训练/评测配置 |

NativeMEM的demo_clean.yml同样关闭随机背景、杂物、灯光、相机距离和桌高变化，并采用LargeView相机。它的demo_rand示例属于新增click_button系列，不能据此把原RMBench任务改成随机背景评测。

Mem4Act的标准设置描述不能当成作者明确公开了task_config=demo_clean；环境选择的直接依据来自官方及上述其他公开实现。

## 与本项目的对齐

当前M5四组配置均为task_config=demo_clean。环境配置维持此值，使用50条本任务官方示范，保留官方任务步骤、动作控制及完整成功判定。

现有实验继续按原约定：250轮、50/100/150/200/250五个检查点、每点固定50个有效初态，五个完整节点择优。已完成及未完成记录保持原含义。

若用于论文间正式数值比较，增加单独的冻结权重评测：沿用demo_clean，在独立于开发用50初态的新100个官方专家有效初态上报告一次完整结果。这个100回合口径用于对外测试，不覆盖现有五节点开发结果；该追加评测尚未运行。

相机输入、图像分辨率、动作分块及按任务/多任务训练属于需要列明的方法设置差异。Mem4Act三相机320×240、九任务联合训练；本项目当前M5单头相机96×96、分任务训练。环境配置一致不等于这些方法设置相同。

## 原始链接

- 官方说明：https://github.com/RoboTwin-Platform/RMBench/blob/main/README.md
- NativeMEM训练仓库：https://github.com/OpenDriveLab/NativeMEM
- NativeMEM评测说明：https://github.com/Ziyeeee/NativeMEM-RMBench/blob/main/README.md
- NativeMEM环境配置：https://github.com/Ziyeeee/NativeMEM-RMBench/blob/main/task_config/demo_clean.yml
- EventVLA批评测：https://github.com/InternRobotics/EventVLA/blob/main/EventVLA/examples/RMBench/eval_batch/run_batch_eval.sh
- Chronos说明：https://github.com/yulinzhouZYL/Chronos/blob/main/README.md
- Mem4Act论文：https://arxiv.org/html/2610.22323v1#A2.SS3
- Mem4Act仓库：https://github.com/HandsomeYun/Mem4Act
