"""M7 matched-checkpoint results and offline diagnostics, without policy feedback."""
import csv
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo
BASE=Path("/home/linzhenghong/project/rmbench_m0_m3")
EXP=BASE/"experiments/rmbench/m7_future_motion_trend"
EPOCHS=[50,100,150,200,250]
def read(path,default=None):
    return json.loads(path.read_text()) if path.exists() else default
def records(path):
    result=[]
    if path.exists():
        for line in path.read_text().splitlines():
            try:result.append(json.loads(line))
            except ValueError:pass
    return result
def collect(root,model):
    result=[]
    for epoch in EPOCHS:
        node=root/f"evaluation/{model}/epoch_{epoch:03d}"
        rows={}
        for path in [node/"episodes.jsonl",*sorted(node.glob("shards/*/episodes.jsonl"))]:
            for row in records(path):rows[row["seed"]]=row
        parent=read(node/"summary.json",{})
        parts=[read(p,{}) for p in node.glob("shards/*/summary.json")]
        complete=len(rows)==50 and (parent.get("complete") or
                 len(parts)>=2 and all(p.get("complete") for p in parts))
        result.append({"epoch":epoch,"episodes":len(rows),"successes":sum(r["success"] for r in rows.values()),
                       "complete":bool(complete),"cases":rows})
    return result
def diagnosis(task,row):
    if task=="press_button":
        target=row["initial_state"]["target_counts"]
        trace=row.get("stage_transitions",[])
        first=next((r for r in trace if r.get("check_button_pressed") or r["button_counts"][2]>0),None)
        before=[r for r in trace if first is None or r["step"]<=first["step"]]
        counts=first["button_counts"][:2] if first else None
        previous=[0,0];wrong_order=False
        for r in trace:
            current=r["button_counts"][:2]
            wrong_order|=current[1]>previous[1] and current[0]!=target[0]
            wrong_order|=current[0]>previous[0] and previous[1]>0
            previous=current
        return {"first_confirmation_step":first["step"] if first else None,
            "target_counts":target,"counts_at_first_confirmation":counts,
            "correct_at_first_confirmation":counts==target if counts is not None else False,
            "overpress_before_confirmation":any(any(x>y for x,y in zip(r["button_counts"][:2],target)) for r in before),
            "underpress_at_confirmation":any(x<y for x,y in zip(counts,target)) if counts is not None else None,
            "wrong_stage_order":bool(wrong_order),"no_confirmation":first is None}
    trace=row.get("stage_transitions",[])
    first=row.get("first_two_finger_contact") or next((r for r in trace if r.get("grasped_objects")),None)
    known="first_contact_correct" in row or any("grasped_objects" in r for r in trace)
    target=row.get("initial_state",{}).get("target_index")
    correct=row.get("first_contact_correct",bool(first and first.get("grasped_objects")==[target]))
    return {"first_target_correct":bool(correct) if known else None,
            "first_selected_indices":first.get("grasped_objects") if first else None,
            "first_selection_step":first.get("step") if first else None,
            "no_two_finger_contact":not bool(first) if known else None,
            "failure_category":row.get("failure_category"),
            "selection_definition":"first simultaneous two-finger object contact; no contact listed separately"}
def cell(node):
    if node["complete"]:return f"{node['successes']}/50（{node['successes']*2}%）"
    return f"已评{node['episodes']}/50，成功{node['successes']}" if node["episodes"] else "待评"
def main():
    queue=read(EXP/"queue.json")
    result={"time":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),"model":"M7","tasks":{},
            "supervisor":read(EXP/"runtime/supervisor_status.json",{})}
    compact=[];pairs=[];curves={}
    lines=["# M7未来运动趋势辅助监督","",
       "更新时间："+result["time"],"",
       "本轮仅press_button与observe_and_pickup种子0，从头训练250轮。128步、趋势损失0.02、前10轮预热；保留原视觉辅助及全部推理路径。20%为每个任务的待验证目标。",""]
    all_done=True
    for job in queue["jobs"]:
        if job["model"]!="M7":continue
        root=Path(job["root"]);task=root.parent.name;reference=Path(job["reference_M5"])
        m5,m7=collect(reference,"M5"),collect(root,"M7")
        csvpath=root/"logs/M7_epochs.csv"
        training=list(csv.DictReader(csvpath.read_text().splitlines())) if csvpath.exists() else []
        trained=read(root/"logs/M7_complete.json",{}).get("epoch")==250
        probes=[read(root/f"analysis/trend_epoch_{e:03d}.json") for e in EPOCHS]
        probes=[p for p in probes if p and p.get("complete")]
        completed=[n for n in m7 if n["complete"]]
        best=max(completed,key=lambda n:(n["successes"],-n["epoch"])) if completed else None
        table=[]
        for a,b in zip(m5,m7):
            per_model={}
            for model,node in [("M5",a),("M7",b)]:
                detail=[]
                for seed,row in sorted(node["cases"].items()):
                    item={"task":task,"model":model,"epoch":node["epoch"],"seed":seed,
                          "success":row["success"],"steps":row["steps"],**diagnosis(task,row)}
                    detail.append(item);compact.append(item)
                per_model[model]={k:v for k,v in node.items() if k!="cases"}
                if task=="press_button":
                    per_model[model]["diagnostic_counts"]={k:sum(bool(r[k]) for r in detail) for k in
                       ["correct_at_first_confirmation","overpress_before_confirmation",
                        "underpress_at_confirmation","wrong_stage_order","no_confirmation"]}
                else:
                    known=[r for r in detail if r["first_target_correct"] is not None]
                    per_model[model]["first_selection"]={"known_cases":len(known),
                       "correct":sum(r["first_target_correct"] for r in known),
                       "no_contact":sum(r["no_two_finger_contact"] for r in known)}
            paired=[]
            for seed in sorted(a["cases"].keys()&b["cases"].keys()):
                x,y=a["cases"][seed],b["cases"][seed]
                item={"task":task,"epoch":a["epoch"],"seed":seed,"M5_success":x["success"],
                      "M7_success":y["success"],"improved":bool(y["success"] and not x["success"]),
                      "regressed":bool(x["success"] and not y["success"])}
                pairs.append(item);paired.append(item)
            table.append({"epoch":a["epoch"],**per_model,
                          "paired":{"episodes":len(paired),"improved":sum(x["improved"] for x in paired),
                                    "regressed":sum(x["regressed"] for x in paired)}})
        data={"epochs_complete":int(training[-1]["epoch"]) if training else 0,
              "training_complete":trained,"complete_eval_nodes":len(completed),
              "best_complete_node":{k:best[k] for k in ["epoch","episodes","successes"]} if best else None,
              "target_reached":bool(best and best["successes"]>=10),
              "trend_probe_complete":len(probes),"trend_probes":probes,"checkpoints":table}
        result["tasks"][task]=data
        all_done&=trained and len(completed)==5 and len(probes)==5
        curves[task]=training
        lines+=["## "+task,"",f"完整训练{data['epochs_complete']}/250轮，完整评测{len(completed)}/5节点，离线运动趋势分析{len(probes)}/5节点。","",
                "| 轮次 | 原M5 | M7 | 已配对回合 |","|---|---|---|---:|"]
        for row in table:
            lines.append(f"| {row['epoch']} | {cell(row['M5'])} | {cell(row['M7'])} | {row['paired']['episodes']} |")
        lines.append("")
    result["complete"]=bool(all_done)
    result["both_tasks_reached_20_percent"]=all(t["target_reached"] for t in result["tasks"].values())
    (EXP/"RESULTS.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n")
    (EXP/"per_episode_results.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in compact))
    with (EXP/"paired_results.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,["task","epoch","seed","M5_success","M7_success","improved","regressed"])
        writer.writeheader();writer.writerows(pairs)
    (EXP/"training_curves.json").write_text(json.dumps(curves,indent=2)+"\n")
    if any(curves.values()):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig,axes=plt.subplots(2,3,figsize=(12,6))
        for row,(task,history) in enumerate(curves.items()):
            for col,(name,label) in enumerate([("ddpm_loss","DDPM"),("goal_loss","Visual goal"),("trend_loss","Motion trend")]):
                if history:
                    axes[row,col].plot([int(r["epoch"]) for r in history],[float(r[name]) for r in history])
                axes[row,col].set_title(task+" | "+label)
                axes[row,col].set_xlabel("Epoch");axes[row,col].grid(alpha=.2)
        fig.tight_layout();fig.savefig(EXP/"training_losses.png",dpi=150);plt.close(fig)
    lines+=["## 机制和检查","",
      "趋势标签仅由state[t+1]-state[t]生成，训练集逐维标准差缩放，近常量维度尺度1；示范末尾使用有效掩码，全部有效动作锚点参与趋势监督。没有事件计数、目标数字或任务专属输入。",
      "两头共享原辅助MLP隐藏层，新增Linear(256,128×14)，总训练参数307066062。正式部署加载原M5模块树，不含趋势输出层；推理参数仍为305355470，辅助头在线执行次数0。",
      "两任务240项共享初始化参数及随机流一致；原两项损失一致，趋势梯度进入共享特征及Mamba；未来标签替换不改变U-Net当前条件；末尾无效步无损失或梯度；TBPTT detach保留。完整检查记录见VALIDATION.json。",
      "固定128步的窗口覆盖见DATA_AUDIT.json。按钮42.54%有效锚点跨阶段边界；观察31.61%。配对专家初态相同、不同目标的后续运动出现分歧，证明窗口包含相关监督信号，不等于已证实闭环收益。","",
      "## 诊断口径","",
      "按钮记录首次确认时普通按钮计数、超按、少按及相对专家顺序的阶段切换；阶段指标仅离线诊断，不改变官方成功规则。观察首次选择以首次双指同时接触对象为代理，无接触单独统计；旧M5日志缺字段时标为未记录，不当作失败。",
      "每个检查点在50条训练示范上额外生成预测与专家128步增量曲线，属于训练内机制诊断。图中的灰色区域为超出示范的无效步，不参与损失。",
      "原M5按钮250轮缺失回合使用已有权重补齐，只作为控制组评测；M5算法、配置与训练权重均未修改。","",
      "## 执行状态","",
      "H200 GPU1/7两卡，每卡最多四个任务槽，当前两项M7训练分卡运行；原M5按钮补评测使用空槽，检查点就绪后安排M7评测与趋势诊断。常规状态每小时记录。北京时间2026-12-01 07:27开始保存断点，07:29:30清理本项目残留进程，07:30前释放算力；不关闭服务器或停止其他用户任务。M5/M6旧训练不恢复。","",
      "[逐回合结果](per_episode_results.jsonl) · [配对结果](paired_results.csv) · [结果汇总](RESULTS.json) · [训练曲线](training_curves.json) · [数据检查](DATA_AUDIT.json) · [实现验证](VALIDATION.json) · [执行进度](progress.md)"]
    (EXP/"REPORT.md").write_text("\n".join(lines)+"\n")
    print(json.dumps({"complete":result["complete"],"tasks":{
        t:{k:v for k,v in d.items() if k in ["epochs_complete","complete_eval_nodes","target_reached"]}
        for t,d in result["tasks"].items()}}),flush=True)
if __name__=="__main__":
    main()
