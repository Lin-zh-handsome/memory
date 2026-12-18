# M5-DGFiLM 分层解耦双流门控调制

默认配置使用原版 M5 的视觉编码器、连续历史、首帧保护的双阈值记忆、交叉注意力、共享融合、关键帧辅助监督和采样方法。动作网络保留 16 步预测窗口，输出第 1 至第 8 索引的 8 个动作。

输入按前一帧观测 526 维、当前帧观测 526 维、连续历史 256 维、共享目标 256 维切分。前后帧共享视觉层归一化，关节状态沿用输入尺度。所有 12 块的第一组归一化后都使用局部调制。中深层 8 块在第二组归一化后加入按通道门控的记忆调制。训练时每个样本以 0.15 的概率同时屏蔽两帧通向深层局部支路的视觉特征。门控仍读取完整的局部摘要，推理关闭屏蔽。每次去噪都使用当前噪声步嵌入和同一份已检索条件。

## 首轮对照

运行入口沿用历史 M5 方块覆盖实验的 protocol.json、reset_seeds.json 和 annotations 目录。旧协议的 models 字段仍为 M5，实际训练模型由 --model 指定，训练记录与权重元数据中均为 M5-DGFiLM。图像除以 255，按原协议缺省项映射到 [-1,1]，再按预训练图像数据集均值方差标准化。教师特征来自冻结的 R3M 模型，形状为 9×512。

在服务器项目根目录下指定本次独立源码部署、原版 M5 结果、已处理示范、官方仿真仓库和实验目录。使用现有 coffee-dp 环境，PYTHONPATH 包含本源码的 implementation、扩散策略源码与 curobo/src。首次运行时准备空目录。恢复时沿用同一实验目录及通过测试的记录。

```bash
mkdir -p "$E"/{logs,seed0/{configs,evaluation,logs}}
cp "$B/configs/protocol.json" "$E/seed0/configs/"
cp "$B/evaluation/reset_seeds.json" "$E/seed0/evaluation/"
set -o pipefail
CUDA_VISIBLE_DEVICES="" python -u -m variants.m5_dgfilm.test_contracts \
  --root "$E" --data "$DATA" 2>&1 | tee "$E/logs/contract_checks.log"
python -u -m variants.m5_dgfilm.run_cover \
  --root "$E" --baseline "$B" --data "$DATA" --rmbench "$RMBENCH"
```

调度入口检查六项测试通过标记，选一张空闲且能渲染的卡。每小时检查一次，任务退出时立即处理。最多同时运行四个工作进程。训练只用种子 0，保存第 50、100、150、200、250 轮各自的指数移动平均权重。每个评测进程每批两个环境，按 [0,12)、[12,24)、[24,36)、[36,50) 分片。保留原有配对顺序和动作噪声种子。

全量结果写入实验目录的 REPORT.md 和 RESULTS.json。原版和新模型按同一轮次比较成功率、盖齐及三次揭盖、六种布局和耗时。总策略耗时包括观测更新和动作预测，另列每次动作重规划耗时。

## 可选配置

模型从配置的 dgfilm 子项读取下列选项。首轮直接使用默认值。配对启动器固定历史协议，这些消融选项留给后续独立实验。

| 选项 | 默认值 | 作用 |
|---|---|---|
| mem_source | hz | 历史与目标共同进入记忆支路。z_only 将历史放回局部流 |
| mem_stages | mid, deep | 中深层注入记忆。加入 shallow 可作全层对照 |
| use_mem_gate | true | 关闭后调制系数固定为 1 |
| gate_hidden_dim | 64 | 门控隐层宽度 |
| deep_vis_drop_prob | 0.15 | 深层局部视觉屏蔽概率 |

离线调试时设置 policy.model.record_gates 为 True。gate_log 按前向顺序累积层级和每个样本的通道门控均值，分析完一次采样后手动清空。默认关闭。

### 指定共享卡运行

显式指定共享卡时，在启动命令中添加 `--shared-gpu "$(nvidia-smi -i 7 --query-gpu=uuid --format=csv,noheader)"`，只在该卡运行。当前实验使用此选项。每次增加工作进程时按每个进程 12 GiB 估计，另外为已有作业预留 48 GiB 显存，其他进程的计算单元使用率三次采样均值达到 30% 时暂缓追加。这是启动前的余量估算。实际资源随共享负载变化。保存评测权重后由文件事件唤醒调度，日常检查间隔仍为一小时。训练阶段最多同时评测三个分片，训练结束后最多同时评测四个分片。
