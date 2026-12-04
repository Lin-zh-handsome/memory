"""Report M5 training seeds1/2 using the agreed fixed-reset, best-of-five protocol."""
import csv
from datetime import datetime
import json
from pathlib import Path
import statistics
from zoneinfo import ZoneInfo
BASE=Path("/home/linzhenghong/project/rmbench_m0_m3")
EXP=BASE/"experiments/rmbench/m5_two_tasks_seeds12_20261201"
EPOCHS=[50,100,150,200,250]
def read(path,default=None):
    try:return json.loads(path.read_text())
    except (FileNotFoundError,json.JSONDecodeError):return default
def records(path):
    result=[]
    if path.exists():
        for line in path.read_text().splitlines():
            try:result.append(json.loads(line))
            except ValueError:pass
    return result
def collect(root):
    result=[]
    for epoch in EPOCHS:
        node=root/f"evaluation/M5/epoch_{epoch:03d}"
        cases={}
        for p in [node/"episodes.jsonl",*sorted(node.glob("shards/*/episodes.jsonl"))]:
            for r in records(p):cases[r["seed"]]=r
        parent=read(node/"summary.json",{})
        shards=[read(p,{}) for p in node.glob("shards/*/summary.json")]
        done=len(cases)==50 and (parent.get("complete") or len(shards)>=2 and all(p.get("complete") for p in shards))
        result.append({"epoch":epoch,"episodes":len(cases),"successes":sum(bool(r["success"]) for r in cases.values()),
                       "complete":bool(done),"cases":cases})
    return result
def completed_groups():
    q=read(EXP/"queue.json")
    return [j["root"] for j in q["jobs"]
            if read(Path(j["root"])/"logs/M5_complete.json",{}).get("epoch")==250 and
            all(n["complete"] for n in collect(Path(j["root"])))]
def cell(node):
    if node["complete"]:return f"{node['successes']}/50（{node['successes']*2}%）"
    return f"已评{node['episodes']}/50，成功{node['successes']}" if node["episodes"] else "待评"
def main():
    q=read(EXP/"queue.json");references=read(EXP/"references.json")
    result={"time":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),"model":"M5","new_training_seeds":[1,2],
            "supervisor":read(EXP/"runtime/supervisor_status.json",{}),"runs":[],"tasks":{}}
    result["campaign_status"]=read(EXP/"logs/campaign_status.json",{})
    result["pause_record"]=read(EXP/"runtime/user_pause_result.json",{})
    result["current_status"]=result["campaign_status"].get("status",result["supervisor"].get("status","unknown"))
    compact=[];pairs=[];curves={}
    lines=["# M5两弱任务补充训练种子1、2","","更新时间："+result["time"],"",
      "只训练M5的press_button与observe_and_pickup种子1、2，共4组。每组50条示范、250轮，50/100/150/200/250轮EMA各评原固定50初态，共1000个新增回合。新种子不代表更换环境初态。","",
      "本轮只改变训练种子。按钮沿用其修正RGB identity，观察后抓取沿用其种子0的range；不在种子对照中变更预处理、阈值、数据、辅助损失、TBPTT或官方规则。","",
      "当前状态："+result["current_status"]+"。用户已于12月2日要求暂停，恢复须等用户明确指令。统一最新分支为codex/latest，完整交接见仓库根目录AGENT_HANDOFF.md。",""]
    new_completed=0;complete_nodes=0;new_episodes=0
    for task,reference in references.items():
        base_nodes=collect(Path(reference["root"]))
        task_runs=[]
        lines+=["## "+task,"","| 训练种子 | 训练 | 50轮 | 100轮 | 150轮 | 200轮 | 250轮 | 五节点正式最佳 |",
                "|---|---|---|---|---|---|---|---|"]
        for seed in [0,1,2]:
            job=next((j for j in q["jobs"] if Path(j["root"]).parent.name==task and Path(j["root"]).name==f"seed{seed}"),None)
            root=Path(job["root"]) if job else Path(reference["root"])
            nodes=collect(root)
            csvpath=root/"logs/M5_epochs.csv"
            history=list(csv.DictReader(csvpath.read_text().splitlines())) if csvpath.exists() else []
            trained=read(root/"logs/M5_complete.json",{}).get("epoch")==250
            epochs=250 if trained else int(history[-1]["epoch"]) if history else 0
            done=trained and all(n["complete"] for n in nodes)
            best=max(nodes,key=lambda n:(n["successes"],-n["epoch"])) if done else None
            info={"task":task,"seed":seed,"root":str(root),"epochs_complete":epochs,"training_complete":trained,
                  "complete_eval_nodes":sum(n["complete"] for n in nodes),"complete":done,
                  "best":{"epoch":best["epoch"],"successes":best["successes"],"success_rate":best["successes"]/50}
                    if best else None,
                  "checkpoints":[{k:v for k,v in n.items() if k!="cases"} for n in nodes]}
            task_runs.append(info)
            if seed:
                result["runs"].append(info)
                new_completed+=done;complete_nodes+=info["complete_eval_nodes"]
                new_episodes+=sum(n["episodes"] for n in nodes)
                curves[f"{task}/seed{seed}"]=history
            for node,baseline in zip(nodes,base_nodes):
                for envseed,r in sorted(node["cases"].items()):
                    compact.append({"task":task,"training_seed":seed,"epoch":node["epoch"],"environment_seed":envseed,
                                    "success":bool(r["success"]),"steps":r["steps"]})
                    if seed and envseed in baseline["cases"]:
                        original=bool(baseline["cases"][envseed]["success"]);current=bool(r["success"])
                        pairs.append({"task":task,"training_seed":seed,"epoch":node["epoch"],"environment_seed":envseed,
                                      "seed0_success":original,"new_seed_success":current,
                                      "improved":current and not original,"regressed":original and not current})
            best_text=f"{best['successes']*2}%（{best['epoch']}轮）" if best else "未评齐"
            lines.append(f"| {seed} | {epochs}/250轮 | "+" | ".join(cell(n) for n in nodes)+" | "+best_text+" |")
        aggregate=None
        if all(r["complete"] for r in task_runs):
            values=[r["best"]["success_rate"] for r in task_runs]
            aggregate={"mean_best_success_rate":statistics.mean(values),
                       "sample_standard_deviation":statistics.stdev(values),"training_seeds":[0,1,2]}
            lines+=["",f"三训练种子五点最佳均值{aggregate['mean_best_success_rate']*100:.2f}%，样本标准差{aggregate['sample_standard_deviation']*100:.2f}个百分点。"]
        result["tasks"][task]={"runs":task_runs,"aggregate":aggregate,"rgb_normalization":reference["rgb_normalization"]}
        lines.append("")
    result.update(complete=new_completed==4,complete_new_groups=new_completed,complete_new_eval_nodes=complete_nodes,
                  new_evaluation_episodes=new_episodes,total_planned_new_evaluation_episodes=1000)
    (EXP/"RESULTS.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    (EXP/"per_episode_results.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in compact))
    with (EXP/"paired_results.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,["task","training_seed","epoch","environment_seed","seed0_success","new_seed_success","improved","regressed"])
        writer.writeheader();writer.writerows(pairs)
    (EXP/"training_curves.json").write_text(json.dumps(curves,indent=2)+"\n")
    if any(curves.values()):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,2,figsize=(10,6))
        for row,task in enumerate(references):
            for col,loss in enumerate(["ddpm_loss","goal_loss"]):
                for seed in [1,2]:
                    history=curves[f"{task}/seed{seed}"]
                    if history:axes[row,col].plot([int(r["epoch"]) for r in history],[float(r[loss]) for r in history],label=f"seed{seed}")
                axes[row,col].set_title(task+" | "+loss);axes[row,col].set_xlabel("Epoch");axes[row,col].grid(alpha=.2)
                if axes[row,col].lines:axes[row,col].legend()
        fig.tight_layout();fig.savefig(EXP/"training_losses.png",dpi=150);plt.close(fig)
    lines+=["## 执行与记录","",
      f"新增4组已完整完成{new_completed}/4，完整评测节点{complete_nodes}/20，已评回合{new_episodes}/1000。训练与评测完成分别统计；各训练种子五节点未全齐时不填写正式最佳，不计算三种子正式均值。","",
      "按最新指令仅使用H200 GPU7一张卡，总计最多四个训练/评测任务。已将四组M5收拢至单卡，训练从原断点续跑，固定50初态与五节点协议不变。每小时常规记录；无须本地电脑保持在线。M6/M7不恢复。","",
      "[执行计划](task_plan.md) · [发现](findings.md) · [进度](progress.md) · [配置队列](queue.json) · [结果汇总](RESULTS.json) · [逐回合记录](per_episode_results.jsonl) · [配对结果](paired_results.csv) · [训练曲线](training_curves.json)"]
    (EXP/"REPORT.md").write_text("\n".join(lines)+"\n")
    print(json.dumps({"complete":result["complete"],"complete_groups":new_completed,
                      "complete_nodes":complete_nodes,"episodes":new_episodes,
                      "status":result["supervisor"].get("status")}),flush=True)
if __name__=="__main__":main()
