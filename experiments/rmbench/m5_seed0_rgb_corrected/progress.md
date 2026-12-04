# 进度

旧队列已保存断点，新队列开始 CPU 阈值校准。

2026-11-26T20:23:42+08:00 按用户要求使用修正 RGB 从头训练剩余六项，GPU 5 设置四个并行槽。

## 2026-11-26 记忆写入阈值文献核对

逐任务训练集统计校准可以作为实现设定。初始化M3到已训练M5的评分一致性、特征分布变化及相邻帧/最近入库事件比较差异，需补机制证据。20%分位数不代表20%写入率。当前训练、阈值和官方规则均未调整。
文献与验证建议：[调研报告](../memory_write_threshold_literature_20261126/REPORT.md)。

## 2026-11-26 双卡运行至11月27日07:30前

使用5号、6号H200，每卡4个任务槽；六项M5种子0均已启动。原四项保存断点并精确恢复，两项新训练已有有效日志。第50轮权重可用后空闲槽加入评测。服务器用户cron已设置北京时间07:25保存停止、07:29清理，仅匹配本批进程，独立于本地联网状态。
[运行与定时说明](../dual_gpu_until_20261127_0730/REPORT.md)。

## 定时停止 2026-11-27T07:29:01.528829+08:00

{"status": "paused", "reason": "scheduled_0730_beijing", "time": "2026-11-27T07:29:01.528829+08:00", "target_time": "2026-11-27T07:30:00+08:00", "forced": false, "remaining": [], "checkpoints": [{"root": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/swap_blocks/seed0", "checkpoint": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/swap_blocks/seed0/checkpoints/M5/latest.pt", "last_resume_record": {"resume_saved": true, "next_epoch": 141, "batch": 419, "global_step": 70419, "checkpoint_seconds": 14.563732109032571}}, {"root": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/battery_try/seed0", "checkpoint": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/battery_try/seed0/checkpoints/M5/latest.pt", "last_resume_record": {"resume_saved": true, "next_epoch": 126, "batch": 369, "global_step": 69494, "checkpoint_seconds": 14.423877286724746}}, {"root": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/rearrange_blocks/seed0", "checkpoint": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/rearrange_blocks/seed0/checkpoints/M5/latest.pt", "last_resume_record": {"resume_saved": true, "next_epoch": 210, "batch": 4, "global_step": 73154, "checkpoint_seconds": 14.044576055370271}}, {"root": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/swap_T/seed0", "checkpoint": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/swap_T/seed0/checkpoints/M5/latest.pt", "last_resume_record": {"resume_saved": true, "next_epoch": 245, "batch": 265, "global_step": 73465, "checkpoint_seconds": 14.301723374053836}}, {"root": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/blocks_ranking_try/seed0", "checkpoint": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/blocks_ranking_try/seed0/checkpoints/M5/latest.pt", "last_resume_record": {"resume_saved": true, "next_epoch": 21, "batch": 818, "global_step": 24118, "checkpoint_seconds": 12.833711391314864}}, {"root": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/press_button/seed0", "checkpoint": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/press_button/seed0/checkpoints/M5/latest.pt", "last_resume_record": {"resume_saved": true, "next_epoch": 57, "batch": 249, "global_step": 24329, "checkpoint_seconds": 15.68125313334167}}]}

## 2026-11-27 07:30前运行窗口结束

07:25保存并正常停止，07:29检查无残留，未强杀；六项轮内断点均存在，5号和6号卡已释放。修正版方块交换第50轮完整48/50（96%），第100轮已评18/50、成功17；电池第50轮已评12/50、成功3；T形块交换第50轮完整2/50（4%）。完整训练轮次依次为方块交换140、电池125、重排209、T形块244、排序20、按钮56。训练与评测保持暂停。
最新汇总：[状态](../m5_seed0_rgb_corrected/STATUS.md)。

## 2026-11-27 单卡优先完成T形块交换

按最新指令只运行修正RGB的M5种子0 T形块交换：GPU 5，1训练+3评测，训练完成后4评测。已从第245轮中途global_step73465恢复；第100、150、200轮评测已进入闭环，第50轮2/50完整结果保留。目标为250轮训练及五节点各50回合全完成。其他任务暂停。此前07:30截止已执行，本轮不设置新的截止时间。
[单任务运行记录](../focus_swap_T_20261127/REPORT.md)。

## 2026-11-27 17:20 T形块交换进度

250轮训练已完成。第50轮2/50（4%）、第100轮11/50（22%）均完整；第150轮已评46/50、成功21，第200轮已评44/50、成功33，第250轮已评28/50、成功26，三节点仍在进行。总计已评218/250回合。单卡GPU 5上四评测进程继续运行，其他任务暂停。

## T形块交换单任务 completed

{"time": "2026-11-27T18:09:19.378908+08:00", "task": "swap_T", "model": "M5", "seed": 0, "rgb_normalization": "identity", "training_complete": true, "evaluations": [{"epoch": 50, "episodes": 50, "successes": 2, "complete": true, "success_rate": 0.04}, {"epoch": 100, "episodes": 50, "successes": 11, "complete": true, "success_rate": 0.22}, {"epoch": 150, "episodes": 50, "successes": 23, "complete": true, "success_rate": 0.46}, {"epoch": 200, "episodes": 50, "successes": 38, "complete": true, "success_rate": 0.76}, {"epoch": 250, "episodes": 50, "successes": 45, "complete": true, "success_rate": 0.9}], "complete": true}

## 2026-11-27 18:09 T形块交换全部完成

修正RGB版本M5种子0已完成250轮训练和五节点各50回合评测：50轮2/50（4%），100轮11/50（22%），150轮23/50（46%），200轮38/50（76%），250轮45/50（90%）。最佳为第250轮90%。调度器和任务进程已正常退出，GPU 5已释放，其他任务继续暂停。
结果入口：[T形块最终结果](../focus_swap_T_20261127/REPORT.md)。

## 2026-11-27T21:29:54.186402+08:00 双卡每卡四进程继续M5种子0

按最新指令使用GPU 5、6，每卡4槽，当前5训练+3评测，从原断点继续其余五项。T形块90%完整结果保留，其他已完成结果保留；模型、训练预算、RGB修正配置、阈值与官方规则不变。训练结束后空闲槽自动执行评测。未设置新的截止时间，任务独立于本地连接。调度PID 634460，监督PID 634399。
运行记录：[双卡恢复](../resume_m5_dual_gpu_20261127/REPORT.md)。

## 2026-11-28 16:35 单卡进度与方块重排完成

按最新指令已于11:26保存四项训练断点并切为仅GPU 5，每卡4槽；当前方块交换、电池、排序三项训练和按钮50轮评测，GPU 6无本批进程。按钮训练保存于第90轮第418步global_step38688，排队继续。无新截止时间。

九任务5/9已全部完成，31/45节点评完。方块重排250轮训练与五节点均完整，成功率32%、56%、100%、100%、100%，同分取较早为150轮100%。方块交换已完成203轮，完整节点当前最佳100%；电池181轮，当前最佳92%；排序40轮暂无评测；按钮89轮，50轮已评16/50、成功0，仍未完成。

[九任务状态](../m5_seed0_rgb_corrected/STATUS.md) · [方块重排完整结果](../complete_rearrange_blocks_20261128/REPORT.md)。

## 2026-11-28 第三章模型与官方评测审查完成

已审主链路并核对45完整节点、2250条逐回合记录，未发现把失败记成功、未来关键帧泄漏或用户侧放宽任务/控制规则。方块重排后三节点几何与阶段核查均符合，T型块成功记录位置/姿态复算符合。当前50回合五节点择优和自定义DP配置应与官方论文口径区分。官方press_button确认键复位对象错误已定位，具体回合影响未验证，本轮不改规则。RGB比较问题按用户指令仅登记，暂不处理。审查未改变当前单卡实验。

[完整审查报告](../chapter3_protocol_audit_20261128/REPORT.md)。

## 2026-11-28T21:31:42.238226+08:00 恢复双卡每卡四槽

最新指令为两张卡、每卡四个并行槽。已保存原单卡三项训练断点，并于21:29在GPU 5/6恢复。当前4训练+3评测：GPU 5有方块交换、电池训练以及按钮50轮和交换200轮两项评测；GPU 6有排序、按钮训练以及交换200轮后段评测。当前可运行工作7项，下一批权重生成后自动补第8槽。

四项训练均已确认恢复，三项评测均进入真实闭环，21:30两卡计算利用率均100%。调度PID 1457873，监督PID 1457813。断点、结果保留，模型、阈值、预算、初态及评测协议不变。无新增截止时间，本地断网继续。
[本轮双卡记录](../resume_dual_gpu_20261128_evening/REPORT.md)。

## 2026-11-29 16:04 M5种子0九任务进度

已完整完成5/9项，训练完成6/9项，完整评测36/45节点。交换250轮训练结束，250轮已评36/50、成功36；电池已完整训练235轮，200轮47/50（94%）；排序74轮，50轮43/50（86%）；按钮164轮，50/100轮0/50与1/50，150轮已评16/50、成功0。其余五项完整结果保留。

仅使用GPU 5/6，每卡配置4槽，当前实际3训练+4评测，共7项；两卡计算利用率均100%。训练为电池、排序、按钮；评测为交换250轮的两个分段和按钮150轮的两个分段。原训练预算、阈值、模型与正式评测规则保持不变。
[本次结果快照](../m5_seed0_progress_20261129/REPORT.md)。

## 2026-11-29 19:15 方块交换全部完成与九任务进度

九任务6/9已全部完成，7/9训练完成，37/45完整评测节点。方块交换五节点96%、96%、100%、100%、100%，第150轮为同分最早最佳；250轮评测17:30完成。电池250轮训练18:22完成，250轮评测已评8/50、成功8；排序已完整87轮，50轮43/50（86%）；按钮已完整200轮，完整50/100轮0/50与1/50，150轮已评40/50、成功1，200轮两个分段刚启动。

GPU 5/6共2训练+5评测，实际进程4+3，各卡上限4；训练为排序、按钮。模型、阈值、250轮预算及正式评测规则不变。
[九任务进度](../m5_seed0_progress_20261129/REPORT.md) · [方块交换完整结果](../complete_swap_blocks_20261129/REPORT.md)。

## 2026-11-29 观察与按钮弱任务诊断

训练动作噪声损失均已明显下降。新增同权重观察回放100000/100001均首次夹错对象且无早动违规，复用100028/100029配对也选错，换样品未改变首次选择。按钮完整100轮49/50最终普通次数不符，普通按压间隔47–51步；448条训练事件的重复按压目标特征余弦中位0.999970，现关键帧目标对次数区分弱。

已提出两个待验证局部改进：显式首帧记忆条件、数字/完成次数/阶段状态监督并将预测状态送入扩散条件。保留原关键帧辅助。先同起点各追加20轮、种子0、同50初态，10/50为20%验收。此次只完成诊断，未启动改进训练，正式队列及规则保持。
[诊断与证据](../observe_button_failure_analysis_20261129/REPORT.md) · [最小试验方案](../observe_button_failure_analysis_20261129/RESEARCH_PLAN.md)。

## 2026-11-29T22:26:52.143394+08:00 当前结果发布

M5种子0九任务完整完成6/9项，训练完成7/9项，完整评测37/45节点。按钮已训练214轮，150轮已评46/50、成功1，200轮已评16/50、成功0；排序92轮，50轮43/50；电池250轮已评30/50、成功28，尚未评完。其余六项完整五节点结果保持。

本次按种子合并并行评测分段，保留未完成状态；未改模型、训练预算、任务规则或运行进程。第三视角视频的数字截断不能当作头相机输入缺失；四条训练样例数字可见，数字识别准确率尚未验证。两项局部改进均未实施。

[本次快照](../m5_seed0_progress_20261129_night/REPORT.md) · [失败诊断](../observe_button_failure_analysis_20261129/REPORT.md)。

## 2026-11-29T23:05:10.925333+08:00 用户暂停当前全部训练与评测

按最新指令停止本项目全部训练、评测、自动调度、恢复监督和后台报告器，当前无残留项目GPU进程；未动其他用户任务。排序断点为第94轮第1063批、109408步；按钮断点为第218轮第370批、93680步，均已写入各自checkpoints/M5/latest.pt。电池250轮保留36/50回合、成功33；按钮150轮保留46/50、成功1，200轮保留22/50、成功0，均未评完。用户准备新模型，旧任务不得自动恢复；本轮未启动任何新训练。

## 2026-11-29T23:26:56.772548+08:00 M6事件进度辅助监督与原M5续跑

M6仅新增已完成事件数量训练辅助，权重0.02、10轮预热；原目标辅助和动作路径保持。当前完整训练9/250轮、完整评测0/5节点、进度离线诊断0/5节点；20%目标尚待验证。原M5使用原工作树/配置/断点继续。两卡各四槽，空槽补独立评测；北京时间2026-11-30 07:30前停止，07:27开始保存，07:29:50清理。

[本次模型与结果](../m6_progress_aux_press_button/REPORT.md)。

## 定时停止 2026-11-30T07:29:50.094126+08:00

{"status": "paused", "reason": "scheduled_0730_beijing", "time": "2026-11-30T07:29:50.094126+08:00", "target_time": "2026-11-30T07:30:00+08:00", "forced": false, "remaining": [], "checkpoints": [{"root": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/swap_blocks/seed0", "checkpoint": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/swap_blocks/seed0/checkpoints/M5/latest.pt", "last_resume_record": {"resume_saved": true, "next_epoch": 251, "batch": 0, "global_step": 125000, "checkpoint_seconds": 6.900561958551407}}, {"root": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/battery_try/seed0", "checkpoint": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/battery_try/seed0/checkpoints/M5/latest.pt", "last_resume_record": {"resume_saved": true, "next_epoch": 251, "batch": 0, "global_step": 138250, "checkpoint_seconds": 5.657512042671442}}, {"root": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/rearrange_blocks/seed0", "checkpoint": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/rearrange_blocks/seed0/checkpoints/M5/latest.pt", "last_resume_record": {"resume_saved": true, "next_epoch": 251, "batch": 0, "global_step": 87500, "checkpoint_seconds": 5.662800234742463}}, {"root": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/swap_T/seed0", "checkpoint": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/swap_T/seed0/checkpoints/M5/latest.pt", "last_resume_record": {"resume_saved": true, "next_epoch": 251, "batch": 0, "global_step": 75000, "checkpoint_seconds": 9.327078974805772}}, {"root": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/blocks_ranking_try/seed0", "checkpoint": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/blocks_ranking_try/seed0/checkpoints/M5/latest.pt", "last_resume_record": {"resume_saved": true, "next_epoch": 111, "batch": 729, "global_step": 128879, "checkpoint_seconds": 6.9707041792571545}}, {"root": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/press_button/seed0", "checkpoint": "/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected/press_button/seed0/checkpoints/M5/latest.pt", "last_resume_record": {"resume_saved": true, "next_epoch": 251, "batch": 0, "global_step": 107500, "checkpoint_seconds": 10.042036621831357}}]}

## 2026-11-30T10:04:20.993641+08:00 定时暂停后的实测结果

07:27:09前本项目工作进程均已退出，07:29:52截止守护确认完成，无强制清理对象。M6完整训练47轮，断点第48轮第25批（20235步），尚无50轮权重或正式评测。47轮去噪损失0.007044、视觉目标损失0.003725、进度损失1.871282；训练锚点进度准确率26.676%、平均绝对误差1.830，均不是闭环成功率。M5完整7/9任务、训练8/9、完整40/45节点；电池最佳94%；按钮200轮2/50，250轮14/50中成功1；排序100轮40/50中成功40，训练断点111轮第729批。当前保持暂停，未启动新作业。

[M5九任务总表](../m6_progress_aux_press_button/M5_NINE_TASKS.md) · [M6结果](../m6_progress_aux_press_button/REPORT.md)。

## 2026-11-30T10:04:24.829373+08:00 M6事件进度辅助监督与原M5续跑

M6仅新增已完成事件数量训练辅助，权重0.02、10轮预热；原目标辅助和动作路径保持。当前完整训练47/250轮、完整评测0/5节点、进度离线诊断0/5节点；20%目标尚待验证。原M5使用原工作树/配置/断点继续。两卡各四槽，空槽补独立评测；北京时间2026-11-30 07:30前停止，07:27开始保存，07:29:50清理。

[本次模型与结果](../m6_progress_aux_press_button/REPORT.md)。

## 2026-11-30T21:02:34.550677+08:00 M7未来运动趋势辅助监督

press_button完整训练0/250轮、评测0/5节点、趋势分析0/5节点；observe_and_pickup完整训练1/250轮、评测0/5节点、趋势分析0/5节点。当前监督状态：running。本轮H200 GPU6单卡四槽，两项M7训练，两个槽先补原M5按钮250轮缺失评测，随后评测M7并生成趋势曲线。M7唯一新增128×14未来增量训练辅助，权重0.02、前10轮预热；保留各任务原M5的RGB、记忆、TBPTT与正式规则。M5算法/训练权重不改，M6保持停止，无新增截止时间。闭环目标是否达到以完整节点为准。

[本次代码与结果](../m7_future_motion_trend/REPORT.md)。

## 2026-11-30T23:17:01.967587+08:00 M7未来运动趋势辅助监督

press_button完整训练4/250轮、评测0/5节点、趋势分析0/5节点；observe_and_pickup完整训练15/250轮、评测0/5节点、趋势分析0/5节点。当前监督状态：running。本轮H200 GPU6/7两卡、每卡最多四槽，两项M7分卡训练，空槽先补原M5按钮250轮，随后评测M7并生成趋势曲线。M7唯一新增128×14未来增量训练辅助，权重0.02、前10轮预热；保留各任务原M5的RGB、记忆、TBPTT与正式规则。M5算法/训练权重不改，M6保持停止。北京时间2026-12-01 07:27开始保存，07:29:30清理残留，07:30前释放算力，仅停止本项目进程。闭环目标是否达到以完整节点为准。

[本次代码与结果](../m7_future_motion_trend/REPORT.md)。

## 2026-11-30T23:17:28.833926+08:00 M7未来运动趋势辅助监督

press_button完整训练4/250轮、评测0/5节点、趋势分析0/5节点；observe_and_pickup完整训练16/250轮、评测0/5节点、趋势分析0/5节点。当前监督状态：running。本轮H200 GPU6/7两卡、每卡最多四槽，两项M7分卡训练，空槽先补原M5按钮250轮，随后评测M7并生成趋势曲线。M7唯一新增128×14未来增量训练辅助，权重0.02、前10轮预热；保留各任务原M5的RGB、记忆、TBPTT与正式规则。M5算法/训练权重不改，M6保持停止。北京时间2026-12-01 07:27开始保存，07:29:30清理残留，07:30前释放算力，仅停止本项目进程。闭环目标是否达到以完整节点为准。

[本次代码与结果](../m7_future_motion_trend/REPORT.md)。

## 2026-11-30T23:32:20.611158+08:00 M7未来运动趋势辅助监督

press_button完整训练5/250轮、评测0/5节点、趋势分析0/5节点；observe_and_pickup完整训练30/250轮、评测0/5节点、趋势分析0/5节点。当前监督状态：running。本轮H200 GPU1/7两卡、每卡最多四槽，两项M7分卡训练，空槽先补原M5按钮250轮，随后评测M7并生成趋势曲线。M7唯一新增128×14未来增量训练辅助，权重0.02、前10轮预热；保留各任务原M5的RGB、记忆、TBPTT与正式规则。M5算法/训练权重不改，M6保持停止。北京时间2026-12-01 07:27开始保存，07:29:30清理残留，07:30前释放算力，仅停止本项目进程。闭环目标是否达到以完整节点为准。

[本次代码与结果](../m7_future_motion_trend/REPORT.md)。

## 2026-12-01T07:27:20.682531+08:00 M7未来运动趋势辅助监督

press_button完整训练43/250轮、评测0/5节点、趋势分析0/5节点；observe_and_pickup完整训练250/250轮、评测2/5节点、趋势分析5/5节点。当前监督状态：stopped。本轮H200 GPU1/7两卡、每卡最多四槽，两项M7分卡训练，空槽先补原M5按钮250轮，随后评测M7并生成趋势曲线。M7唯一新增128×14未来增量训练辅助，权重0.02、前10轮预热；保留各任务原M5的RGB、记忆、TBPTT与正式规则。M5算法/训练权重不改，M6保持停止。北京时间2026-12-01 07:27开始保存，07:29:30清理残留，07:30前释放算力，仅停止本项目进程。闭环目标是否达到以完整节点为准。

[本次代码与结果](../m7_future_motion_trend/REPORT.md)。

## 2026-12-01T16:54:43.321997+08:00 M5两弱任务训练种子1、2

用户决定回到M5，press_button与observe_and_pickup分别从头训练seed1/seed2，共4组；每组250轮，五检查点各50原固定初态，五完整节点取最高，同分取早。仅改变训练种子，各任务RGB、阈值、目标和数据分别沿用其M5 seed0。当前状态waiting_for_gpu，新增完整组0/4、评测节点0/20、回合0/1000。无空卡时每小时检查并等待，最多两张空卡，每卡最多四槽。M6/M7保持暂停；未新指定停止截止时间。

[本轮配置和结果](../m5_two_tasks_seeds12_20261201/REPORT.md)。

## 2026-12-01T18:54:43.336698+08:00 M5两弱任务训练种子1、2

用户决定回到M5，press_button与observe_and_pickup分别从头训练seed1/seed2，共4组；每组250轮，五检查点各50原固定初态，五完整节点取最高，同分取早。仅改变训练种子，各任务RGB、阈值、目标和数据分别沿用其M5 seed0。当前状态running，新增完整组0/4、评测节点0/20、回合0/1000。无空卡时每小时检查并等待，最多两张空卡，每卡最多四槽。M6/M7保持暂停；未新指定停止截止时间。

[本轮配置和结果](../m5_two_tasks_seeds12_20261201/REPORT.md)。

## 2026-12-01T19:19:58.085043+08:00 M5两弱任务训练种子1、2

用户决定回到M5，press_button与observe_and_pickup分别从头训练seed1/seed2，共4组；每组250轮，五检查点各50原固定初态，五完整节点取最高，同分取早。仅改变训练种子，各任务RGB、阈值、目标和数据分别沿用其M5 seed0。当前状态running，新增完整组0/4、评测节点0/20、回合0/1000。按最新指令GPU7单卡，总计最多四个任务，按原断点继续，每小时常规记录。M6/M7保持暂停；未新指定停止截止时间。

[本轮配置和结果](../m5_two_tasks_seeds12_20261201/REPORT.md)。

## 2026-12-01T20:19:58.105149+08:00 M5两弱任务训练种子1、2

用户决定回到M5，press_button与observe_and_pickup分别从头训练seed1/seed2，共4组；每组250轮，五检查点各50原固定初态，五完整节点取最高，同分取早。仅改变训练种子，各任务RGB、阈值、目标和数据分别沿用其M5 seed0。当前状态running，新增完整组0/4、评测节点0/20、回合28/1000。按最新指令GPU7单卡，总计最多四个任务，按原断点继续，每小时常规记录。M6/M7保持暂停；未新指定停止截止时间。

[本轮配置和结果](../m5_two_tasks_seeds12_20261201/REPORT.md)。

## 2026-12-02T10:23:58.244856+08:00 M5两弱任务训练种子1、2

用户决定回到M5，press_button与observe_and_pickup分别从头训练seed1/seed2，共4组；每组250轮，五检查点各50原固定初态，五完整节点取最高，同分取早。仅改变训练种子，各任务RGB、阈值、目标和数据分别沿用其M5 seed0。当前状态stopped，新增完整组0/4、评测节点3/20、回合182/1000。按最新指令GPU7单卡，总计最多四个任务，按原断点继续，每小时常规记录。M6/M7保持暂停；未新指定停止截止时间。

[本轮配置和结果](../m5_two_tasks_seeds12_20261201/REPORT.md)。

## 2026-12-04T18:10:14.164246+08:00 M5两弱任务训练种子1、2

用户决定回到M5，press_button与observe_and_pickup分别从头训练seed1/seed2，共4组；每组250轮，五检查点各50原固定初态，五完整节点取最高，同分取早。仅改变训练种子，各任务RGB、阈值、目标和数据分别沿用其M5 seed0。当前状态paused，新增完整组0/4、评测节点3/20、回合182/1000。按最新指令GPU7单卡，总计最多四个任务，按原断点继续，每小时常规记录。M6/M7保持暂停；未新指定停止截止时间。

[本轮配置和结果](../m5_two_tasks_seeds12_20261201/REPORT.md)。

## 2026-12-04T18:10:17.221023+08:00 最新统一分支

GitHub统一分支为codex/latest（最新进度），接手入口为仓库根目录AGENT_HANDOFF.md。M5/M6/M7分支历史已纳入统一合并，当前执行主线仍是M5；M6/M7完整代码在implementation/variants下分目录保留。当前保持用户2026-12-02的暂停，现无本轮训练、评测、调度进程；本次仅发布记录，不恢复实验。独立暂停证据、精确断点和剩余评测节点已补齐。以后新进度从codex/latest发布。
