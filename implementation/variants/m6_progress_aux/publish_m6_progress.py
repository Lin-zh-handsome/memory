"""Publish only M6 code, compact results and planning; keep weights/videos on server."""
from datetime import datetime
import json
from pathlib import Path
import shutil
import subprocess
from zoneinfo import ZoneInfo
BASE=Path("/home/linzhenghong/project/rmbench_m0_m3")
REPO=BASE/"source/m6-progress-aux"
EXPERIMENT=BASE/"experiments/rmbench/m6_progress_aux_press_button"
CODE=REPO/"implementation/rmbench"
def prepare():
    subprocess.run(["/home/linzhenghong/miniconda3/envs/coffee-dp/bin/python",
                    str(CODE/"report_m6_progress.py"),"--root",str(EXPERIMENT)],check=True)
    results=json.loads((EXPERIMENT/"RESULTS.json").read_text())
    stamp=results["time"]
    text=(f"\n## {stamp} M6事件进度辅助监督与原M5续跑\n\n"
          f"M6仅新增已完成事件数量训练辅助，权重0.02、10轮预热；原目标辅助和动作路径保持。"
          f"当前完整训练{results['epochs_complete']}/250轮、完整评测{results['complete_eval_nodes']}/5节点、"
          f"进度离线诊断{results['completed_progress_probes']}/5节点；20%目标"
          +("已有完整节点达到。" if results["target_reached"] else "尚待验证。")
          +"原M5使用原工作树/配置/断点，本次两卡各四槽补独立评测；当前状态以REPORT为准。"
          "北京时间2026-11-30 07:30前停止，07:27开始保存，07:29:50清理。"
          "\n\n[本次模型与结果](../m6_progress_aux_press_button/REPORT.md)。\n")
    for folder in ["chapter3_planning","m5_seed0_rgb_corrected","m5_ablation_seeds"]:
        for name in ["task_plan.md","findings.md","progress.md"]:
            src=BASE/"experiments/rmbench"/folder/name
            with src.open("a") as handle:handle.write(text.replace("\n","\n"))
            dst=REPO/"experiments/rmbench"/folder/name
            shutil.copy2(src,dst)
    dest=REPO/"experiments/rmbench/m6_progress_aux_press_button"
    dest.mkdir(parents=True,exist_ok=True)
    files=["task_plan.md","findings.md","progress.md","REPORT.md","RESULTS.json","VALIDATION.json",
           "LABEL_STATISTICS.json","M5_NINE_TASKS.md","M5_NINE_TASKS.json","per_episode_results.jsonl","paired_results.csv","queue.json",
           "runtime/launch.json","runtime/deadline_guard.py","runtime/deadline_status.json",
           "runtime/timing_note.json","runtime/validate_m6.py","logs/stop_schedule.json",
           "logs/stop_result.json","logs/stop_graceful.json","logs/stop_force.json"]
    files += [str(p.relative_to(EXPERIMENT)) for p in (EXPERIMENT/"reference").glob("*.json")]
    run=EXPERIMENT/"press_button/seed0"
    files += [str(p.relative_to(EXPERIMENT)) for p in (run/"configs").glob("*.json")]
    files += [str(p.relative_to(EXPERIMENT)) for p in (run/"analysis").glob("progress_epoch_*.json")]
    files += ["press_button/seed0/logs/M6_epochs.csv","press_button/seed0/logs/M6_train.log",
              "press_button/seed0/logs/M6_complete.json"]
    for epoch in [50,100,150,200,250]:
        for name in ["summary.json","evaluation_protocol.json"]:
            files.append(f"press_button/seed0/evaluation/M6/epoch_{epoch:03d}/{name}")
    for relative in files:
        src=EXPERIMENT/relative
        if src.is_file():
            dst=dest/relative
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,dst)
    handoff=REPO/"experiments/rmbench/HANDOFF.md"
    body=handoff.read_text()
    marker="## 当前执行 · M6事件进度监督"
    if marker in body:
        begin=body.index(marker);end=body.index("\n## ",begin+len(marker))
        body=body[:begin]+body[end+1:]
    elif "## 当前执行" in body:
        body=body.replace("## 当前执行","## 此前发布状态",1)
    header=(marker+"\n\n"+f"快照：{stamp}。M6按钮种子0，{results['epochs_complete']}/250轮，"
            f"{results['complete_eval_nodes']}/5完整节点。M5保持原模型和断点；当前状态以REPORT为准。"
            "\n\n[模型与结果](m6_progress_aux_press_button/REPORT.md) · "
            "[第三章计划](chapter3_planning/task_plan.md) · [第三章发现](chapter3_planning/findings.md) · "
            "[第三章进度](chapter3_planning/progress.md) · [网页版ChatGPT](https://chatgpt.com/)\n\n")
    first=body.find("\n")+1
    handoff.write_text(body[:first]+"\n"+header+body[first:].lstrip())
    return results

if __name__=="__main__":
    data=prepare()
    print(json.dumps({"epoch":data["epochs_complete"],"complete_nodes":data["complete_eval_nodes"]}))
