"""Paired checkpoint results, offline button-count diagnostics and training curves."""
import csv,json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
BASE=Path("/home/linzhenghong/project/rmbench_m0_m3")
EXP=BASE/"experiments/rmbench/m5_r3m_press_button"
EPOCHS=[50,100,150,200,250]
def read(p,default=None):
    return json.loads(p.read_text()) if p.exists() else default
def rows(p):
    return [json.loads(s) for s in p.read_text().splitlines() if s] if p.exists() else []
def button(row):
    first=next((r for r in row.get("stage_transitions",[])
                if r.get("button_counts",[0,0,0])[2]>0 or r.get("check_button_pressed")),None)
    target=row.get("initial_state",{}).get("target_counts",row.get("final",{}).get("target_counts"))
    counts=first["button_counts"][:2] if first else None
    delta=[a-b for a,b in zip(counts,target)] if counts is not None and target is not None else None
    return {"first_confirm_counts":counts,"target_counts":target,
            "first_confirm_correct":all(d==0 for d in delta) if delta is not None else None,
            "over_press":any(d>0 for d in delta) if delta is not None else None,
            "under_press":any(d<0 for d in delta) if delta is not None else None}
def collect(root):
    out=[]
    for epoch in EPOCHS:
        node=root/f"evaluation/M5/epoch_{epoch:03d}"
        cases={}
        for p in [node/"episodes.jsonl",*sorted(node.glob("shards/*/episodes.jsonl"))]:
            for r in rows(p):cases[r["seed"]]=r
        cases=[{**r,**button(r)} for _,r in sorted(cases.items())]
        out.append({"epoch":epoch,"episodes":len(cases),"successes":sum(r["success"] for r in cases),
                    "complete":len(cases)==50,"cases":cases,
                    "first_confirm_observed":sum(r["first_confirm_correct"] is not None for r in cases),
                    "first_confirm_correct":sum(r["first_confirm_correct"] is True for r in cases),
                    "over_press":sum(r["over_press"] is True for r in cases),
                    "under_press":sum(r["under_press"] is True for r in cases)})
    return out
def main():
    reference=Path(read(EXP/"references.json")["reference_seed0"])
    models={"M5":collect(reference),"M5-R3M":collect(EXP)}
    curves={}
    for name,root in [("M5",reference),("M5-R3M",EXP)]:
        p=root/"logs/M5_epochs.csv"
        curves[name]=list(csv.DictReader(p.read_text().splitlines())) if p.exists() else []
    status=read(EXP/"runtime/supervisor_status.json",{"status":"prepared"})
    best={}
    for name,nodes in models.items():
        best[name]=max(nodes,key=lambda n:(n["successes"],-n["epoch"]))["epoch"] if all(n["complete"] for n in nodes) else None
    result={"time":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),"status":status,
            "complete":bool(read(EXP/"logs/M5_complete.json",{}).get("epoch")==250 and best["M5-R3M"] is not None),
            "protocol":"250 epochs; five checkpoints x original 50 resets; best only after all five complete",
            "best_epoch":best,"models":{name:[{k:v for k,v in n.items() if k!="cases"} for n in nodes] for name,nodes in models.items()},
            "preflight":read(EXP/"preflight.json",{}),"calibration":read(EXP/"configs/event_threshold_calibration.json"),
            "completed_training_epochs":int(curves["M5-R3M"][-1]["epoch"]) if curves["M5-R3M"] else 0}
    result["closed_run"]=read(EXP/"runtime/closure_verification.json",{})
    result["evaluation_resume"]=read(EXP/"runtime/evaluation_resume_20261207/status.json",{})
    result["completed_eval_nodes"]=sum(n["complete"] for n in models["M5-R3M"])
    result["completed_evaluation_episodes"]=sum(n["episodes"] for n in models["M5-R3M"])
    (EXP/"RESULTS.json").write_text(json.dumps(result,indent=2)+"\n")
    (EXP/"training_curves.json").write_text(json.dumps(curves,indent=2)+"\n")
    compact=[];paired=[]
    for name,nodes in models.items():
        for node in nodes:
            compact.extend({"model_name":name,"epoch":node["epoch"],**r} for r in node["cases"])
    for old,new in zip(models["M5"],models["M5-R3M"]):
        oldmap={r["seed"]:r for r in old["cases"]}
        for r in new["cases"]:
            if r["seed"] in oldmap:
                b=oldmap[r["seed"]]
                paired.append({"epoch":new["epoch"],"seed":r["seed"],"m5_success":b["success"],"r3m_success":r["success"],
                               "m5_first_confirm_correct":b["first_confirm_correct"],
                               "r3m_first_confirm_correct":r["first_confirm_correct"],
                               "m5_over_press":b["over_press"],"r3m_over_press":r["over_press"],
                               "m5_under_press":b["under_press"],"r3m_under_press":r["under_press"]})
    (EXP/"per_episode_results.jsonl").write_text("".join(json.dumps(r)+"\n" for r in compact))
    if paired:
        with (EXP/"paired_results.csv").open("w",newline="") as f:
            w=csv.DictWriter(f,list(paired[0]));w.writeheader();w.writerows(paired)
    def score(n):
        return f"{n['successes']}/50（{n['successes']*2}%）" if n["complete"] else f"已评{n['episodes']}/50，成功{n['successes']}"
    lines=["# M5-R3M：按按钮预训练初始化实验","",f"更新时间：{result['time']}；状态：{status.get('status')}。","",
           "仅在线ResNet18卷积改为官方R3M初始化并端到端微调；原M5算法、RGB identity＋ImageNet标准化、96→84裁剪、学习率1e-4、50示范、250轮、TBPTT与EMA保持不变。冻结教师目标直接复用，学生教师独立。",
           "","当前用户授权：仅评测M5-R3M按按钮Seed0，最多一张空闲GPU、四个评测进程；完成五个原固定50回合节点后释放。本轮无时刻截止。其他旧队列保持暂停。","",
           f"已完成训练：{result['completed_training_epochs']}/250轮。五个完整节点择优；未完成不填正式最佳。","",
           "| 轮数 | 原M5 | M5-R3M | 首次确认次数正确 | 超按 / 少按 |",
           "|---|---|---|---|---|"]
    for old,new in zip(models["M5"],models["M5-R3M"]):
        lines.append(f"| {new['epoch']} | {score(old)} | {score(new)} | {new['first_confirm_correct']}/{new['episodes']}（确认已观察{new['first_confirm_observed']}） | {new['over_press']} / {new['under_press']} |")
    lines+=["","首次确认统计读取已有逐回合状态日志，不反馈给策略；未确认单列。某回合可能一侧超按、另一侧少按，两项可重叠。原日志按控制步记录，首次确认时刻精度受原日志采样粒度限制。","",
            "## 必要检查","",f"预训练卷积20个张量严格继承；179个非视觉参数初值和初始化后随机状态与M5一致。推理参数305,355,470，与原M5相同；视觉输出512维。真实样本检查视觉有梯度并经AdamW更新，独立冻结教师未变。",
            "","原DP的BN→GN转换保留：继承卷积，BN仿射与运行统计丢弃，GN权重/偏置为1/0。详见preflight.json。","",
            "## 记忆阈值","",json.dumps(result["calibration"],ensure_ascii=False,indent=2) if result["calibration"] else "等待空卡后按原CUDA方法正式标定；CPU预计算仅作准备，单独保留。","",
            "[计划](task_plan.md) · [发现](findings.md) · [进度](progress.md) · [网页版ChatGPT](https://chatgpt.com/)"]
    closure=result["closed_run"]
    if closure:
        lines+=["","## 上一轮07:30截止记录（历史）","",
            "上一轮控制器停止："+closure["controller_stopped_at"]+"；守护结束："+closure["watchdog_finished_at"]+"。",
            "该轮完成250轮训练，截止时仅评8回合，成功1回合；此记录作为历史保留。",
            "旧训练中评测启动延迟已记录。当前使用独立纯评测队列，全部检查点已存在，调度不再依赖训练或新权重通知。"]
    resume=result["evaluation_resume"]
    if resume:
        lines+=["","## 本轮继续评测","",
            "状态："+resume.get("status","unknown")+"；用户已明确恢复仅评测，原07:30时刻不用于本轮。",
            f"已评{result['completed_evaluation_episodes']}/250回合，完整节点{result['completed_eval_nodes']}/5。保留原8回合，训练权重不变。",
            "每个节点仍是同一50初态，按0–26、26–50两个原分片，每批2回合；单卡最多4个评测进程，按检查点顺序填满可用评测槽。",
            "仅在所有五节点完整后给正式最佳；完成或用户停止时结束本轮GPU进程，其他实验仍暂停。"]
    if result["complete"]:
        epoch=best["M5-R3M"]
        node=next(n for n in models["M5-R3M"] if n["epoch"]==epoch)
        lines+=["","## 五节点正式结果","",
                f"M5-R3M最佳第{epoch}轮：{node['successes']}/50（{node['successes']*2}%）；五节点全部完成，同分选较早。",
                "原M5最佳第200轮2/50（4%）。逐回合配对及首次确认计数见paired_results.csv、per_episode_results.jsonl。"]
    (EXP/"REPORT.md").write_text("\n".join(lines)+"\n")
    if curves["M5-R3M"]:
        import matplotlib
        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
        fig,axes=plt.subplots(1,3,figsize=(13,3.6))
        for axis,key in zip(axes,["total_loss","ddpm_loss","goal_loss"]):
            for name,history in curves.items():
                if history:axis.plot([int(r["epoch"]) for r in history],[float(r[key]) for r in history],label=name)
            axis.set(xlabel="Epoch",ylabel=key);axis.legend();axis.grid(alpha=.2)
        fig.tight_layout();fig.savefig(EXP/"training_losses.png",dpi=160);plt.close(fig)
    return result
if __name__=="__main__":main()
