"""Summarize M6 and paired M5 outcomes; simulator counts are offline diagnostics."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

BASE=Path("/home/linzhenghong/project/rmbench_m0_m3")
EPOCHS=[50,100,150,200,250]
def read(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default
def rows(path):
    result=[]
    if path.exists():
        for line in path.read_text().splitlines():
            try:result.append(json.loads(line))
            except ValueError:pass
    return result
def nodes(root,model):
    result=[]
    for epoch in EPOCHS:
        directory=root/f"evaluation/{model}/epoch_{epoch:03d}"
        cases={}
        for path in [directory/"episodes.jsonl",*sorted(directory.glob("shards/*/episodes.jsonl"))]:
            for row in rows(path):cases[row["seed"]]=row
        summaries=[read(path,{}) for path in directory.glob("shards/*/summary.json")]
        parent=read(directory/"summary.json",{})
        complete=len(cases)==50 and (parent.get("complete") or
                  len(summaries)>=2 and all(s.get("complete") for s in summaries))
        result.append({"epoch":epoch,"episodes":len(cases),"successes":sum(r["success"] for r in cases.values()),
                       "complete":bool(complete),"cases":cases})
    return result
def button_diagnostic(row):
    target=row["initial_state"]["target_counts"]
    trace=row.get("stage_transitions",[])
    first=next((s for s in trace if s.get("check_button_pressed") or s["button_counts"][2]>0),None)
    before=[s for s in trace if first is None or s["step"]<=first["step"]]
    previous=[0,0]
    wrong_stage=False
    for s in trace:
        current=s["button_counts"][:2]
        if current[1]>previous[1] and current[0]!=target[0]:wrong_stage=True
        if current[0]>previous[0] and previous[1]>0:wrong_stage=True
        previous=current
    counts=first["button_counts"][:2] if first else None
    return {
      "first_confirmation_step":first["step"] if first else None,
      "counts_at_first_confirmation":counts,
      "correct_at_first_confirmation":counts==target if counts is not None else False,
      "overpress_before_confirmation":any(any(x>y for x,y in zip(s["button_counts"][:2],target)) for s in before),
      "underpress_at_confirmation":any(x<y for x,y in zip(counts,target)) if counts is not None else None,
      "wrong_stage_order":wrong_stage,
      "no_confirmation":first is None,
      "target_counts":target,
      "final_counts":row["final"]["button_counts"][:2]}
def compact(model,node):
    return [{"model":model,"epoch":node["epoch"],"seed":seed,"success":r["success"],"steps":r["steps"],
             **button_diagnostic(r)} for seed,r in sorted(node["cases"].items())]
def metrics(rows):
    return {key:sum(bool(r[key]) for r in rows) for key in [
      "correct_at_first_confirmation","overpress_before_confirmation","underpress_at_confirmation",
      "wrong_stage_order","no_confirmation"]}
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    args=parser.parse_args()
    root=args.root;run=root/"press_button/seed0"
    baseline=BASE/"experiments/rmbench/m5_seed0_rgb_corrected/press_button/seed0"
    m5,m6=nodes(baseline,"M5"),nodes(run,"M6")
    all_cases=[];paired=[];summaries=[]
    for a,b in zip(m5,m6):
        ra,rb=compact("M5",a),compact("M6",b)
        all_cases.extend(ra+rb)
        pair=[]
        for seed in sorted(a["cases"].keys() & b["cases"].keys()):
            x,y=a["cases"][seed],b["cases"][seed]
            pair.append({"epoch":a["epoch"],"seed":seed,"M5_success":x["success"],
                         "M6_success":y["success"],"improved":bool(y["success"] and not x["success"]),
                         "regressed":bool(x["success"] and not y["success"])})
        paired.extend(pair)
        summaries.append({"epoch":a["epoch"],
          "M5":{**{k:v for k,v in a.items() if k!="cases"},"diagnostics":metrics(ra)},
          "M6":{**{k:v for k,v in b.items() if k!="cases"},"diagnostics":metrics(rb)},
          "paired":{"episodes":len(pair),"improved":sum(r["improved"] for r in pair),
                    "regressed":sum(r["regressed"] for r in pair)}})
    completed=[n for n in m6 if n["complete"]]
    best=max(completed,key=lambda n:(n["successes"],-n["epoch"])) if completed else None
    probes=[read(run/f"analysis/progress_epoch_{e:03d}.json") for e in EPOCHS]
    probes=[p for p in probes if p and p.get("complete")]
    log=run/"logs/M6_epochs.csv"
    epochs=list(csv.DictReader(log.read_text().splitlines())) if log.exists() else []
    trained=read(run/"logs/M6_complete.json",{}).get("epoch")==250
    complete=trained and len(completed)==5 and len(probes)==5
    payload={"time":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
      "status":"completed" if complete else "paused_deadline" if
                read(root/"logs/stop_result.json",{}).get("status")=="paused" else "in_progress",
      "epochs_complete":int(epochs[-1]["epoch"]) if epochs else 0,
      "training_complete":trained,"complete_eval_nodes":len(completed),"completed_progress_probes":len(probes),
      "target_successes":10,"target_episodes":50,
      "target_reached":best is not None and best["successes"]>=10,
      "best_complete_node":{k:best[k] for k in ["epoch","episodes","successes"]} if best else None,
      "nodes":summaries,"progress_probes":probes,
      "validation":read(root/"VALIDATION.json",{}),
      "labels":read(root/"LABEL_STATISTICS.json",{}),
      "diagnostic_definition":"wrong_stage_order is deviation from expert left-then-middle order, not an added official success rule; counts only used offline",
      "timing_note":read(root/"runtime/timing_note.json",{})}
    (root/"RESULTS.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2)+"\n")
    (root/"per_episode_results.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in all_cases))
    with (root/"paired_results.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,["epoch","seed","M5_success","M6_success","improved","regressed"])
        writer.writeheader();writer.writerows(paired)
    text=["# M6：事件进度辅助监督的按钮任务验证","",
          "更新时间："+payload["time"],"","当前状态："+payload["status"],"",
          f"M6已完整训练{payload['epochs_complete']}/250轮，正式评测完成{len(completed)}/5节点，离线进度诊断完成{len(probes)}/5节点。",
          "达到20%目标。" if payload["target_reached"] else "20%为待验证目标，目前没有达到该目标的完整节点证据。","",
          "## 单一新增变量","",
          "保留M5全部动作路径、关键帧辅助、记忆规则、TBPTT和数据顺序，仅在256维共享特征上增加256→128→11的训练专用进度分类头。进度标签计end_frame≤t的已结束事件，覆盖全部25952有效锚点；损失0.02，前10轮预热。",
          "50条示范共448事件：398次普通按压、50次确认。每回合从0计数，最大有效进度10。正式推理加载原M5模块树，删除新增头；推理参数量305355470，训练参数量306639833。","",
          "## 闭环评测与配对","",
          "| 轮次 | M5原版 | M6 | 共同初态配对数 | M6新增成功 | M6退步 |",
          "|---|---|---|---:|---:|---:|"]
    def cell(n):
        return f"{n['successes']}/50（{n['successes']*2}%）" if n["complete"] else (f"已评{n['episodes']}/50，成功{n['successes']}" if n["episodes"] else "待评")
    for node in summaries:
        pair=node["paired"]
        text.append(f"| {node['epoch']} | {cell(node['M5'])} | {cell(node['M6'])} | {pair['episodes']} | {pair['improved']} | {pair['regressed']} |")
    text+=["","正式评分沿用相同50初态、50/100/150/200/250五节点取最高。成功判定与控制沿原实现；不完整节点只报告已评回合和成功数。",
      "首次确认次数正确、超按、少按和错误阶段切换见RESULTS.json及逐回合表。阶段切换按专家顺序定义，只作诊断，不改变官方成功判定。各问题可重叠，不相加作为失败总数。","",
      "## 进度监督与时间依赖分析","",
      "训练CSV独立记录去噪、目标特征、进度分类三个损失以及进度准确率、平均绝对误差。每个检查点另在50条训练示范上计算EMA进度指标，明确属于训练内诊断；与留一示范的纯时间基线比较，并保持时刻、首帧和当前两帧不变打乱历史顺序，检查预测变化。辅助头仅在这项离线分析中运行，正式动作推理不执行。",
      "目前已有的完成诊断数量："+str(len(probes))+"。","",
      "## 调度与定时停止","",
      "两张GPU，每卡四槽；GPU5优先M6、GPU6优先M5，空槽补独立评测。M5使用原工作树和原配置，不应用M6改动。07:27停止并保存，07:29:50最终清理，确保北京时间2026-11-30 07:30前释放本项目GPU资源。未完成训练可从已保存断点恢复。",
      "初期3轮耗时字段有局部变量覆盖问题，已保存断点修复并续跑；仅影响耗时记录，不影响损失、优化器更新或采样。异常字段不用于速度估算。","",
      "[M5九任务总表](M5_NINE_TASKS.md) · [结果与诊断](RESULTS.json) · [逐回合结果](per_episode_results.jsonl) · [配对结果](paired_results.csv) · [实现验证](VALIDATION.json) · [计划](task_plan.md) · [进度](progress.md)"]
    (root/"REPORT.md").write_text("\n".join(text)+"\n")
    print(json.dumps({"epoch":payload["epochs_complete"],"complete_nodes":len(completed),"target_reached":payload["target_reached"]}),flush=True)
if __name__=="__main__":
    main()
