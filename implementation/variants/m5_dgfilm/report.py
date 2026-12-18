"""Paired Cover Blocks report from the existing M5 per-episode schema."""
import json
from statistics import mean

from rmbench.report_m5 import EPOCHS, best_epoch, read_results, stage_metrics

MODEL = "M5-DGFiLM"


def metrics(rows):
    result = stage_metrics(rows)
    result["lost_at_second"] = result["first"] - result["second"]
    result["second_given_first"] = result["second"] / result["first"] if result["first"] else None
    observe = mean(r["observe_seconds"] for r in rows)
    predict = mean(r["predict_seconds"] for r in rows)
    result.update(observe_s_per_episode=observe, predict_s_per_episode=predict,
                  total_policy_s_per_episode=observe + predict,
                  predict_ms_per_replan=1000 * sum(r["predict_seconds"] for r in rows)
                  / sum(r["replans"] for r in rows))
    return result


def summarize(run, model, seeds):
    results = read_results(run, model)
    nodes = {}
    layouts = {}
    for epoch, rows in results.items():
        if [row["seed"] for row in rows] != seeds:
            raise ValueError(f"Unexpected initial condition order at {model} epoch {epoch}")
        layouts[epoch] = [row["initial_state"]["uncover_order"] for row in rows]
        nodes[epoch] = metrics(rows)
        if len(nodes[epoch]["layouts"]) != 6:
            raise ValueError("Expected the six Cover Blocks layouts")
    return nodes, layouts


def report(root, baseline):
    run = root / "seed0"
    seeds = json.loads((run / "evaluation/reset_seeds.json").read_text())["seeds"]
    m5, order = summarize(baseline, "M5", seeds)
    dg, new_order = summarize(run, MODEL, seeds)
    if new_order != order:
        raise ValueError("Layouts do not match the historical M5 run")
    best, reference = best_epoch(dg), best_epoch(m5)
    lines = [
        "# 方块覆盖 · 原版 M5 与 M5-DGFiLM", "",
        "训练种子 0，50 条官方示范，每个节点用同序 50 个合格初态闭环评测指数移动平均权重。"
        "采用旧 M5 图像归一化、阈值和空间目标标签。并列时取较早轮次。", "",
        f"原版最佳为第 {reference} 轮 {m5[reference]['success']}/50，"
        f"新模型最佳为第 {best} 轮 {dg[best]['success']}/50，"
        f"最佳值相差 {2*(dg[best]['success'] - m5[reference]['success']):+d} 个百分点。", "",
        "## 同轮成功率与揭盖阶段", "",
        "四阶段的分母都是 50。二揭掉点表示首揭正确、随后未通过二揭的回合数。", "",
        "| 轮次 | 模型 | 成功 | 盖齐 | 首揭对 | 二揭对 | 三揭对 | 二揭掉点 | 二揭通过率（首揭对中） |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    timing = ["## 平均推理时间", "",
              "每回合策略耗时为观测更新与动作预测之和。单次重规划时间按总动作预测耗时除以总重规划次数计算。"
              "不同的并发负载与回合长度会影响实测耗时。", "",
              "| 轮次 | 模型 | 观测秒/回合 | 动作秒/回合 | 策略秒/回合 | 动作毫秒/次重规划 |",
              "|---:|---|---:|---:|---:|---:|"]
    keys = ("success", "covered", "first", "second", "third")
    for ep in EPOCHS:
        for name, node in (("M5", m5[ep]), (MODEL, dg[ep])):
            cells = " | ".join(f"{node[k]}/50 ({node[k]/50:.0%})" for k in keys)
            rate = node["second_given_first"]
            label = "无首揭成功" if rate is None else f"{rate:.1%}"
            lines.append(f"| {ep} | {name} | {cells} | {node['lost_at_second']} | {label} |")
            timing.append(f"| {ep} | {name} | {node['observe_s_per_episode']:.2f} | "
                          f"{node['predict_s_per_episode']:.2f} | {node['total_policy_s_per_episode']:.2f} | "
                          f"{node['predict_ms_per_replan']:.2f} |")
    lines += ["", "## 红、绿、蓝位置分组成功率", "",
              "各格依次为原版 M5 和新模型，括号内为该布局回合数。", "",
              "| 颜色位置 | " + " | ".join(f"第 {e} 轮" for e in EPOCHS) + " |",
              "|---|---:|---:|---:|---:|---:|"]
    for layout, row in sorted(m5[reference]["layouts"].items()):
        n = row["episodes"]
        cells = [f"{m5[e]['layouts'][layout]['success']/n:.1%} / "
                 f"{dg[e]['layouts'][layout]['success']/n:.1%}" for e in EPOCHS]
        lines.append(f"| {layout}（{n}） | " + " | ".join(cells) + " |")
    lines += ["", *timing, "", "[完整统计](RESULTS.json) · [实验协议](seed0/configs/protocol.json)"]
    payload = {"complete": True, "task": "cover_blocks", "seed": 0, "models": {"M5": m5, MODEL: dg},
               "best_epochs": {"M5": reference, MODEL: best}}
    (root / "REPORT.md").write_text("\n".join(lines) + "\n")
    (root / "RESULTS.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False,
                                                  allow_nan=False) + "\n")
