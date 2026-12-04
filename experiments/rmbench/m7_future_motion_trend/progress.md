# 进度

2026-11-30T20:45:25.002738+08:00 开始M7独立方案。资源最新指令：仅一张H200、四个训练/评测任务槽，不恢复M6或其他任务。

M7核心标签、共享辅助分支、掩码MSE与三项损失记录已实现；原M5工作树的算法代码未改。

两项任务全部必要检查通过：240项共享参数及初始化随机流与原M5一致；数据对齐、掩码、趋势梯度、未来标签不进入动作条件、TBPTT detach及部署模块树一致均通过。新增460544个训练参数，正式推理仍305355470参数，辅助头在线调用为0。

已提交独立服务器监督进程，H200 GPU5单卡、2训练+2评测槽，首个检查点前实际为两项训练；仅M7两任务，不恢复M5或M6，无新增停止截止时间。

原M5按钮第250轮仅完成14/50回合。为满足各检查点完整配对要求，使用已有原M5权重补齐该节点的剩余评测，不重训或修改M5、不增加其他任务。两段评测先使用两个评测槽，M7两项训练继续。队列备注的首次写入因转义错误未执行，已修正。

GPU5在准备期间被其他用户占用，首次启动在分配前退出，未启动任何训练；改为GPU6（GPU-8667433d-39d2-34a0-76d0-b1d2d1a30314），仍只占一张卡。无需重复模型验证。

首次GPU6调度因独立实验根目录缺logs子目录而在启动工作进程前退出，已补齐目录并让状态写入自动创建目录；没有任何训练更新丢失。随后重新提交同一配置。

## 2026-11-30 21:01 启动确认

GPU6已运行四个任务：两项M7从头训练、原M5按钮250轮的两个补评测分段。监督772135、调度772207、训练772273/772274。观察后抓取已完整1轮，按钮已超过100训练步；三项损失有限。GPU5旧启动说明已被GPU6取代。服务器独立运行，不依赖本地联网；本轮没有新截止时间。

## 2026-11-30T21:02:34.550677+08:00 M7未来运动趋势辅助监督

press_button完整训练0/250轮、评测0/5节点、趋势分析0/5节点；observe_and_pickup完整训练1/250轮、评测0/5节点、趋势分析0/5节点。当前监督状态：running。本轮H200 GPU6单卡四槽，两项M7训练，两个槽先补原M5按钮250轮缺失评测，随后评测M7并生成趋势曲线。M7唯一新增128×14未来增量训练辅助，权重0.02、前10轮预热；保留各任务原M5的RGB、记忆、TBPTT与正式规则。M5算法/训练权重不改，M6保持停止，无新增截止时间。闭环目标是否达到以完整节点为准。

[本次代码与结果](REPORT.md)。

代码与启动记录已推送GitHub分支codex/m7-future-motion，提交a6fbb29；完成发布进程804381等待监督772135退出后自动汇总并推送。常规状态由监督每小时记录，不持续人工轮询。

完成发布等待进程已改用服务器支持的系统等待方式，现PID806892，等待监督772135；最终代码提交96c58b1已确认推送。前述804381已退出，不影响训练。

## 2026-11-30T23:15:45.803692+08:00 双卡与截止时间

用户追加GPU7，最多GPU6/7两卡，每卡最多四槽。配置7:27保存、7:29:30清理、12月1日7:30前释放；已启动独立服务器定时守护并安装本用户crontab备份，只匹配本实验队列进程，不关服务器。准备保存现有训练断点后恢复双卡。

## 2026-11-30T23:17:01.869882+08:00 双卡已启动

监督1147598、调度1147669。GPU7运行M7按钮训练及原M5按钮250轮两段评测；GPU6运行M7观察后抓取训练。当前实际4项任务，每卡最多4槽，检查点就绪再补评测，不复制训练。迁移前保存：按钮第5轮第185批/1905步；观察第16轮第77批/2327步。训练设置、数据、权重与评分协议未改。独立定时守护1146865已armed，crond正常且已安装本用户备份：12月1日07:27开始保存，07:29:30清理本队列残留，07:29:45备份清理，07:30前释放算力。只操作本项目同账号精确匹配的任务，不关服务器、不动其他用户。

## 2026-11-30T23:17:01.967587+08:00 M7未来运动趋势辅助监督

press_button完整训练4/250轮、评测0/5节点、趋势分析0/5节点；observe_and_pickup完整训练15/250轮、评测0/5节点、趋势分析0/5节点。当前监督状态：running。本轮H200 GPU6/7两卡、每卡最多四槽，两项M7分卡训练，空槽先补原M5按钮250轮，随后评测M7并生成趋势曲线。M7唯一新增128×14未来增量训练辅助，权重0.02、前10轮预热；保留各任务原M5的RGB、记忆、TBPTT与正式规则。M5算法/训练权重不改，M6保持停止。北京时间2026-12-01 07:27开始保存，07:29:30清理残留，07:30前释放算力，仅停止本项目进程。闭环目标是否达到以完整节点为准。

[本次代码与结果](REPORT.md)。

## 2026-11-30T23:17:28.833926+08:00 M7未来运动趋势辅助监督

press_button完整训练4/250轮、评测0/5节点、趋势分析0/5节点；observe_and_pickup完整训练16/250轮、评测0/5节点、趋势分析0/5节点。当前监督状态：running。本轮H200 GPU6/7两卡、每卡最多四槽，两项M7分卡训练，空槽先补原M5按钮250轮，随后评测M7并生成趋势曲线。M7唯一新增128×14未来增量训练辅助，权重0.02、前10轮预热；保留各任务原M5的RGB、记忆、TBPTT与正式规则。M5算法/训练权重不改，M6保持停止。北京时间2026-12-01 07:27开始保存，07:29:30清理残留，07:30前释放算力，仅停止本项目进程。闭环目标是否达到以完整节点为准。

[本次代码与结果](REPORT.md)。

## 2026-11-30T23:31:34.498890+08:00 GPU6迁移至GPU1

用户要求让出GPU6，GPU1检查为空闲后接替。仅GPU6的M7观察后抓取保存断点并退出；GPU7的按钮训练与两路M5补评测保留原PID，由新调度接管，没有重启。新配置仅GPU1/7两卡，每卡最多四槽；原12月1日07:27保存、07:29:30清理、07:30前释放的时间不变，系统定时备份保留。

## 2026-11-30T23:32:20.611158+08:00 M7未来运动趋势辅助监督

press_button完整训练5/250轮、评测0/5节点、趋势分析0/5节点；observe_and_pickup完整训练30/250轮、评测0/5节点、趋势分析0/5节点。当前监督状态：running。本轮H200 GPU1/7两卡、每卡最多四槽，两项M7分卡训练，空槽先补原M5按钮250轮，随后评测M7并生成趋势曲线。M7唯一新增128×14未来增量训练辅助，权重0.02、前10轮预热；保留各任务原M5的RGB、记忆、TBPTT与正式规则。M5算法/训练权重不改，M6保持停止。北京时间2026-12-01 07:27开始保存，07:29:30清理残留，07:30前释放算力，仅停止本项目进程。闭环目标是否达到以完整节点为准。

[本次代码与结果](REPORT.md)。

## 2026-12-01T07:27:20.682531+08:00 M7未来运动趋势辅助监督

press_button完整训练43/250轮、评测0/5节点、趋势分析0/5节点；observe_and_pickup完整训练250/250轮、评测2/5节点、趋势分析5/5节点。当前监督状态：stopped。本轮H200 GPU1/7两卡、每卡最多四槽，两项M7分卡训练，空槽先补原M5按钮250轮，随后评测M7并生成趋势曲线。M7唯一新增128×14未来增量训练辅助，权重0.02、前10轮预热；保留各任务原M5的RGB、记忆、TBPTT与正式规则。M5算法/训练权重不改，M6保持停止。北京时间2026-12-01 07:27开始保存，07:29:30清理残留，07:30前释放算力，仅停止本项目进程。闭环目标是否达到以完整节点为准。

[本次代码与结果](REPORT.md)。

## 定时停止 2026-12-01T07:29:30.075402+08:00

{"status": "paused", "reason": "scheduled_0730_beijing", "time": "2026-12-01T07:29:30.075402+08:00", "target_time": "2026-12-01T07:30:00+08:00", "forced": false, "remaining": [], "checkpoints": [{"root": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m7_future_motion_trend/press_button/seed0", "checkpoint": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m7_future_motion_trend/press_button/seed0/checkpoints/M7/latest.pt", "last_resume_record": {"resume_saved": true, "next_epoch": 44, "batch": 313, "global_step": 18803, "checkpoint_seconds": 6.382756973616779}}, {"root": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m7_future_motion_trend/observe_and_pickup/seed0", "checkpoint": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m7_future_motion_trend/observe_and_pickup/seed0/checkpoints/M7/latest.pt", "last_resume_record": {"resume_saved": true, "next_epoch": 251, "batch": 0, "global_step": 37500, "checkpoint_seconds": 9.462493219412863}}, {"root": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/press_button/seed0", "checkpoint": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/press_button/seed0/checkpoints/M5/latest.pt", "last_resume_record": {"resume_saved": true, "next_epoch": 251, "batch": 0, "global_step": 107500, "checkpoint_seconds": 10.042036621831357}}]}

## 定时停止 2026-12-01T07:29:46.452079+08:00

{"status": "paused", "reason": "scheduled_0730_beijing", "time": "2026-12-01T07:29:46.452079+08:00", "target_time": "2026-12-01T07:30:00+08:00", "forced": false, "remaining": [], "checkpoints": [{"root": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m7_future_motion_trend/press_button/seed0", "checkpoint": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m7_future_motion_trend/press_button/seed0/checkpoints/M7/latest.pt", "last_resume_record": {"resume_saved": true, "next_epoch": 44, "batch": 313, "global_step": 18803, "checkpoint_seconds": 6.382756973616779}}, {"root": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m7_future_motion_trend/observe_and_pickup/seed0", "checkpoint": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m7_future_motion_trend/observe_and_pickup/seed0/checkpoints/M7/latest.pt", "last_resume_record": {"resume_saved": true, "next_epoch": 251, "batch": 0, "global_step": 37500, "checkpoint_seconds": 9.462493219412863}}, {"root": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/press_button/seed0", "checkpoint": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/press_button/seed0/checkpoints/M5/latest.pt", "last_resume_record": {"resume_saved": true, "next_epoch": 251, "batch": 0, "global_step": 107500, "checkpoint_seconds": 10.042036621831357}}]}

## 2026-12-04T18:10:17.221023+08:00 最新统一分支

GitHub统一分支为codex/latest（最新进度），接手入口为仓库根目录AGENT_HANDOFF.md。M5/M6/M7分支历史已纳入统一合并，当前执行主线仍是M5；M6/M7完整代码在implementation/variants下分目录保留。当前保持用户2026-12-02的暂停，现无本轮训练、评测、调度进程；本次仅发布记录，不恢复实验。独立暂停证据、精确断点和剩余评测节点已补齐。以后新进度从codex/latest发布。
