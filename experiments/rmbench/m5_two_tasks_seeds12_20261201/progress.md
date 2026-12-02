# 进度

2026-12-01T16:47:28.542090+08:00 准备四组M5，协议已核对，等待启动。

2026-12-01 16:49：启动检查时GPU6/7已被其他作业占用，八卡均有进程，首次监督在启动任何训练前退出。四组尚未训练。已改为服务器后台等待空卡，按每小时检查一次，下一次17:49:41；一旦有空卡自动启动，最多两张，不占用已有作业的卡。

## 2026-12-01T16:54:43.321997+08:00 M5两弱任务训练种子1、2

用户决定回到M5，press_button与observe_and_pickup分别从头训练seed1/seed2，共4组；每组250轮，五检查点各50原固定初态，五完整节点取最高，同分取早。仅改变训练种子，各任务RGB、阈值、目标和数据分别沿用其M5 seed0。当前状态waiting_for_gpu，新增完整组0/4、评测节点0/20、回合0/1000。无空卡时每小时检查并等待，最多两张空卡，每卡最多四槽。M6/M7保持暂停；未新指定停止截止时间。

[本轮配置和结果](REPORT.md)。

## 2026-12-01T18:54:43.336698+08:00 M5两弱任务训练种子1、2

用户决定回到M5，press_button与observe_and_pickup分别从头训练seed1/seed2，共4组；每组250轮，五检查点各50原固定初态，五完整节点取最高，同分取早。仅改变训练种子，各任务RGB、阈值、目标和数据分别沿用其M5 seed0。当前状态running，新增完整组0/4、评测节点0/20、回合0/1000。无空卡时每小时检查并等待，最多两张空卡，每卡最多四槽。M6/M7保持暂停；未新指定停止截止时间。

[本轮配置和结果](REPORT.md)。

## 2026-12-01T19:18:28.493213+08:00 单卡四任务

用户指定只占一张卡，已收拢GPU7、总计最多4个任务。GPU7现有作业保留原PID；GPU6作业保存断点后迁入同卡。训练种子1/2、250轮预算、五检查点各50固定初态及所有M5算法配置不变。M6/M7仍暂停，无新增截止时间。

单卡启动实测：GPU7仅4组GPU进程，2条seed1训练＋观察seed1第50轮2段评测；GPU6已无本实验GPU进程。seed2按钮保留15轮第304批/6324步，观察保留52轮第79批/7729步，空槽后继续，原固定初态与训练预算不变。

## 2026-12-01T19:19:58.085043+08:00 M5两弱任务训练种子1、2

用户决定回到M5，press_button与observe_and_pickup分别从头训练seed1/seed2，共4组；每组250轮，五检查点各50原固定初态，五完整节点取最高，同分取早。仅改变训练种子，各任务RGB、阈值、目标和数据分别沿用其M5 seed0。当前状态running，新增完整组0/4、评测节点0/20、回合0/1000。按最新指令GPU7单卡，总计最多四个任务，按原断点继续，每小时常规记录。M6/M7保持暂停；未新指定停止截止时间。

[本轮配置和结果](REPORT.md)。

## 2026-12-01T20:19:58.105149+08:00 M5两弱任务训练种子1、2

用户决定回到M5，press_button与observe_and_pickup分别从头训练seed1/seed2，共4组；每组250轮，五检查点各50原固定初态，五完整节点取最高，同分取早。仅改变训练种子，各任务RGB、阈值、目标和数据分别沿用其M5 seed0。当前状态running，新增完整组0/4、评测节点0/20、回合28/1000。按最新指令GPU7单卡，总计最多四个任务，按原断点继续，每小时常规记录。M6/M7保持暂停；未新指定停止截止时间。

[本轮配置和结果](REPORT.md)。

## 2026-12-02T10:22:56.025902+08:00 用户暂停

已停止本实验全部训练、评测和调度，断点及已完成回合保留；未动其他用户任务。恢复须等待用户新指令。

[{"task": "press_button", "seed": "seed1", "checkpoint": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_two_tasks_seeds12_20261201/press_button/seed1/checkpoints/M5/latest.pt", "last_resume_record": {"resume_saved": true, "next_epoch": 100, "batch": 141, "global_step": 42711, "checkpoint_seconds": 10.559113875031471}}, {"task": "press_button", "seed": "seed2", "checkpoint": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_two_tasks_seeds12_20261201/press_button/seed2/checkpoints/M5/latest.pt", "last_resume_record": {"resume_saved": true, "next_epoch": 81, "batch": 179, "global_step": 34579, "checkpoint_seconds": 10.488486403599381}}, {"task": "observe_and_pickup", "seed": "seed1", "checkpoint": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_two_tasks_seeds12_20261201/observe_and_pickup/seed1/checkpoints/M5/latest.pt", "last_resume_record": {"resume_saved": true, "next_epoch": 251, "batch": 0, "global_step": 37500, "checkpoint_seconds": 9.544031950645149}}, {"task": "observe_and_pickup", "seed": "seed2", "checkpoint": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_two_tasks_seeds12_20261201/observe_and_pickup/seed2/checkpoints/M5/latest.pt", "last_resume_record": {"resume_saved": true, "next_epoch": 251, "batch": 0, "global_step": 37500, "checkpoint_seconds": 7.992571035400033}}]

## 2026-12-02T10:23:58.244856+08:00 M5两弱任务训练种子1、2

用户决定回到M5，press_button与observe_and_pickup分别从头训练seed1/seed2，共4组；每组250轮，五检查点各50原固定初态，五完整节点取最高，同分取早。仅改变训练种子，各任务RGB、阈值、目标和数据分别沿用其M5 seed0。当前状态stopped，新增完整组0/4、评测节点3/20、回合182/1000。按最新指令GPU7单卡，总计最多四个任务，按原断点继续，每小时常规记录。M6/M7保持暂停；未新指定停止截止时间。

[本轮配置和结果](REPORT.md)。
