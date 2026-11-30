"""Publish M7 compact results and plans; checkpoints and raw tensors stay on server."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from zoneinfo import ZoneInfo
BASE=Path("/home/linzhenghong/project/rmbench_m0_m3")
REPO=BASE/"source/m7-future-motion"
EXP=BASE/"experiments/rmbench/m7_future_motion_trend"
CODE=REPO/"implementation/rmbench"
FOLDERS=["chapter3_planning","m5_seed0_rgb_corrected","m5_ablation_seeds"]
def prepare():
    subprocess.run([sys.executable,str(CODE/"report_m7.py")],check=True)
    results=json.loads((EXP/"RESULTS.json").read_text())
    stamp=results["time"]
    status=results["supervisor"].get("status","unknown")
    details="；".join(f"{t}完整训练{d['epochs_complete']}/250轮、评测{d['complete_eval_nodes']}/5节点、趋势分析{d['trend_probe_complete']}/5节点"
                     for t,d in results["tasks"].items())
    summary=(f"\n## {stamp} M7未来运动趋势辅助监督\n\n"
      +details+"。当前监督状态："+status+"。"
      "本轮H200 GPU1/7两卡、每卡最多四槽，两项M7分卡训练，空槽先补原M5按钮250轮，随后评测M7并生成趋势曲线。"
      "M7唯一新增128×14未来增量训练辅助，权重0.02、前10轮预热；保留各任务原M5的RGB、记忆、TBPTT与正式规则。"
      "M5算法/训练权重不改，M6保持停止。北京时间2026-12-01 07:27开始保存，07:29:30清理残留，07:30前释放算力，仅停止本项目进程。"
      +("两任务全部训练与评测完成。" if results["complete"] else "闭环目标是否达到以完整节点为准。")
      +"\n\n[本次代码与结果](../m7_future_motion_trend/REPORT.md)。\n")
    for folder in FOLDERS:
        for name in ["task_plan.md","findings.md","progress.md"]:
            src=BASE/"experiments/rmbench"/folder/name
            with src.open("a") as handle:handle.write(summary)
            dst=REPO/"experiments/rmbench"/folder/name
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,dst)
    with (EXP/"progress.md").open("a") as handle:handle.write(summary.replace("../m7_future_motion_trend/REPORT.md","REPORT.md"))
    if results["complete"]:
        plan=EXP/"task_plan.md"
        plan.write_text(plan.read_text().replace("- [ ] 汇总训练曲线","- [x] 汇总训练曲线"))
    files=["task_plan.md","findings.md","progress.md","REPORT.md","RESULTS.json","VALIDATION.json","DATA_AUDIT.json",
      "source_jobs.json","queue.json","per_episode_results.jsonl","paired_results.csv","training_curves.json",
      "training_losses.png","runtime/launch.json","runtime/run_campaign.py","runtime/validate_m7.py",
      "runtime/validation.log","runtime/supervisor_status.json","runtime/deadline_guard.py",
      "runtime/deadline_status.json","runtime/adopt_gpu7.json","runtime/publication_watcher.json","logs/stop_schedule.json",
      "logs/stop_graceful.json","logs/stop_force.json","logs/stop_result.json"]
    for task in ["press_button","observe_and_pickup"]:
        run=EXP/task/"seed0"
        files.extend(str(p.relative_to(EXP)) for p in (run/"configs").glob("*.json"))
        files.extend(str(p.relative_to(EXP)) for p in (run/"analysis").glob("*.json"))
        files.extend(str(p.relative_to(EXP)) for p in (run/"analysis").glob("expert_future_motion_pair.png"))
        files.extend(str(p.relative_to(EXP)) for p in (run/"analysis").glob("trend_epoch_*/*.png"))
        files.extend(f"{task}/seed0/logs/{name}" for name in ["M7_train.log","M7_epochs.csv","M7_complete.json"])
        for epoch in [50,100,150,200,250]:
            for name in ["summary.json","evaluation_protocol.json"]:
                files.append(f"{task}/seed0/evaluation/M7/epoch_{epoch:03d}/{name}")
    dest=REPO/"experiments/rmbench/m7_future_motion_trend"
    for relative in files:
        src=EXP/relative
        if src.is_file():
            dst=dest/relative
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,dst)
    handoff=REPO/"experiments/rmbench/HANDOFF.md"
    body=handoff.read_text()
    marker="## 当前执行 · M7未来运动趋势监督"
    if marker in body:
        start=body.index(marker)
        end=body.find("\n## ",start+len(marker))
        body=body[:start]+(body[end+1:] if end>=0 else "")
    elif "## 当前执行" in body:
        body=body.replace("## 当前执行","## 此前发布状态",1)
    header=(marker+"\n\n快照："+stamp+"。"+details+"。当前状态："+status+"。\n\n"
      "[M7模型与结果](m7_future_motion_trend/REPORT.md) · "
      "[第三章计划](chapter3_planning/task_plan.md) · [第三章发现](chapter3_planning/findings.md) · "
      "[第三章进度](chapter3_planning/progress.md) · [网页版ChatGPT](https://chatgpt.com/)\n\n")
    first=body.find("\n")+1
    handoff.write_text(body[:first]+"\n"+header+body[first:].lstrip())
    return results
def commit():
    paths=["implementation/rmbench","experiments/rmbench/m7_future_motion_trend","experiments/rmbench/HANDOFF.md"]
    for folder in FOLDERS:
        paths.extend(f"experiments/rmbench/{folder}/{name}" for name in ["task_plan.md","findings.md","progress.md"])
    subprocess.run(["git","add","--",*paths],cwd=REPO,check=True)
    dirty=subprocess.run(["git","diff","--cached","--quiet"],cwd=REPO)
    if dirty.returncode:
        author=subprocess.check_output(["git","log","-1","--format=%an"],cwd=REPO,text=True).strip()
        email=subprocess.check_output(["git","log","-1","--format=%ae"],cwd=REPO,text=True).strip()
        subprocess.run(["git","-c","user.name="+author,"-c","user.email="+email,"commit","-m",
                        "Implement M7 future-motion supervision and publish experiment progress"],cwd=REPO,check=True)
    return subprocess.check_output(["git","rev-parse","--short","HEAD"],cwd=REPO,text=True).strip()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--commit",action="store_true")
    parser.add_argument("--wait-for",type=int)
    parser.add_argument("--push",action="store_true")
    args=parser.parse_args()
    credential=os.environ.pop("RMB_CREDENTIAL",None)
    if args.wait_for:
        subprocess.run(["tail","--pid="+str(args.wait_for),"-f","/dev/null",
                        "--sleep-interval=60"],check=True)
    result=prepare()
    revision=commit() if args.commit else None
    if args.push:
        env=os.environ.copy()
        if credential:env["RMB_CREDENTIAL"]=credential
        env["GIT_TERMINAL_PROMPT"]="0"
        helper='!f() { if [ "$1" = get ]; then printf "%s\\n" "$RMB_CREDENTIAL"; fi; }; f'
        command=["git","-c","credential.helper=","-c","credential.helper="+helper,
                 "-c","http.proxy=http://127.0.0.1:17890"]
        failure=None
        for attempt in range(3):
            try:
                subprocess.run([*command,"push","origin","HEAD:refs/heads/codex/m7-future-motion"],
                               cwd=REPO,env=env,check=True,timeout=120)
                remote=subprocess.check_output([*command,"ls-remote","origin","refs/heads/codex/m7-future-motion"],
                                               cwd=REPO,env=env,text=True,timeout=30).split()[0]
                failure=None
                break
            except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as error:
                failure=type(error).__name__
        state={"time":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),"pushed":failure is None,
               "revision":revision,"complete":result["complete"]}
        if failure:state["error"]=failure
        else:state["remote_commit"]=remote
        (EXP/"runtime/publication_status.json").write_text(json.dumps(state,indent=2)+"\n")
        print(json.dumps(state),flush=True)
        if failure:raise RuntimeError("GitHub publication failed: "+failure)
if __name__=="__main__":
    main()
