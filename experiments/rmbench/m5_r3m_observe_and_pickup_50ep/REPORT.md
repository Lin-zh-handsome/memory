# M5-R3M观察后抓取：50轮验证

状态：GPU4训练已实际开始，详见runtime/status.json。Seed0，训练50轮后只评第50轮，固定原50个初态。训练一份，之后4路评测，每路batch2。

使用修复后的identity RGB，原M5观察任务为旧range；新50轮学习率预算也与旧250轮轨迹不同，因此先判断闭环表现，不把差异全部归因预训练。官方挡板、控制与成功判定不变。

[计划](task_plan.md) · [发现](findings.md) · [进度](progress.md) · [启动快照](STARTUP.json)
