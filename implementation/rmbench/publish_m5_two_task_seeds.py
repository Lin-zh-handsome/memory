"""Publish compact M5 seed1/2 results; training assets stay on the server."""
import argparse
from datetime import datetime
import json,os,shutil,subprocess,sys
from pathlib import Path
from zoneinfo import ZoneInfo
BASE=Path("/home/linzhenghong/project/rmbench_m0_m3")
REPO=BASE/"source/latest"
CODE=REPO/"implementation/rmbench"
EXP=BASE/"experiments/rmbench/m5_two_tasks_seeds12_20261201"
FOLDERS=["chapter3_planning","m5_ablation_seeds","m5_seed0_rgb_corrected"]
def prepare():
    subprocess.run([sys.executable,str(CODE/"report_m5_two_task_seeds.py")],check=True)
    result=json.loads((EXP/"RESULTS.json").read_text())
    stamp=result["time"];status=result.get("current_status",result["supervisor"].get("status","unknown"))
    summary=(f"\n## {stamp} M5两弱任务训练种子1、2\n\n"
      "用户决定回到M5，press_button与observe_and_pickup分别从头训练seed1/seed2，共4组；"
      "每组250轮，五检查点各50原固定初态，五完整节点取最高，同分取早。"
      "仅改变训练种子，各任务RGB、阈值、目标和数据分别沿用其M5 seed0。"
      f"当前状态{status}，新增完整组{result['complete_new_groups']}/4、评测节点{result['complete_new_eval_nodes']}/20、回合{result['new_evaluation_episodes']}/1000。"
      "按最新指令GPU7单卡，总计最多四个任务，按原断点继续，每小时常规记录。M6/M7保持暂停；未新指定停止截止时间。"
      "\n\n[本轮配置和结果](../m5_two_tasks_seeds12_20261201/REPORT.md)。\n")
    for folder in FOLDERS:
        for name in ["task_plan.md","findings.md","progress.md"]:
            src=BASE/"experiments/rmbench"/folder/name
            with src.open("a") as handle:handle.write(summary)
            dst=REPO/"experiments/rmbench"/folder/name
            dst.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(src,dst)
    with (EXP/"progress.md").open("a") as handle:
        handle.write(summary.replace("../m5_two_tasks_seeds12_20261201/REPORT.md","REPORT.md"))
    plan=EXP/"task_plan.md"
    body=plan.read_text()
    confirmation=EXP/"runtime/startup_confirmation.json"
    if confirmation.exists() and len(json.loads(confirmation.read_text()))==4:
        body=body.replace("- [ ] 启动M5四组训练","- [x] 启动M5四组训练")
    if result["complete"]:
        body=body.replace("- [ ] 每组完成","- [x] 每组完成").replace("- [ ] 逐训练种子取","- [x] 逐训练种子取").replace("- [ ] 同步代码","- [x] 同步代码")
    plan.write_text(body)
    files=["task_plan.md","findings.md","progress.md","queue.json","references.json","REPORT.md","RESULTS.json",
           "per_episode_results.jsonl","paired_results.csv","training_curves.json","training_losses.png",
           "runtime/run_campaign.py","runtime/launch.json","runtime/controller_launch.json",
           "runtime/supervisor_status.json","runtime/startup_confirmation.json","runtime/adopt_gpu7.json","runtime/publication_watcher.json",
           "runtime/pause_requested.json","runtime/user_pause_result.json",
           "logs/campaign_status.json","logs/stop_schedule.json","logs/stop_result.json"]
    for task in ["press_button","observe_and_pickup"]:
        files.append(f"{task}/reset_seeds.json")
        for seed in [1,2]:
            run=EXP/task/f"seed{seed}"
            files.extend(str(p.relative_to(EXP)) for p in (run/"configs").glob("*.json"))
            files.extend(f"{task}/seed{seed}/logs/{name}" for name in ["M5_train.log","M5_epochs.csv","M5_complete.json"])
            for epoch in [50,100,150,200,250]:
                for name in ["summary.json","evaluation_protocol.json"]:
                    files.append(f"{task}/seed{seed}/evaluation/M5/epoch_{epoch:03d}/{name}")
    dest=REPO/"experiments/rmbench/m5_two_tasks_seeds12_20261201"
    for relative in files:
        src=EXP/relative
        if src.is_file():
            dst=dest/relative;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
    handoff=REPO/"experiments/rmbench/HANDOFF.md"
    text=handoff.read_text()
    marker="## 当前执行 · M5两弱任务训练种子1、2"
    if marker in text:
        first=text.index(marker);end=text.find("\n## ",first+len(marker))
        text=text[:first]+(text[end+1:] if end>=0 else "")
    elif "## 当前执行" in text:text=text.replace("## 当前执行","## 此前发布状态",1)
    first=text.find("\n")+1
    header=(marker+"\n\n统一最新分支：codex/latest。 [完整接手入口](../../AGENT_HANDOFF.md)。\n\n快照："+stamp+"。当前状态："+status+"。"
            "两任务各训练种子1、2，共4组，模型为原M5；固定50初态、250轮、五节点择优。\n\n"
            "[本轮配置与结果](m5_two_tasks_seeds12_20261201/REPORT.md) · "
            "[第三章计划](chapter3_planning/task_plan.md) · [发现](chapter3_planning/findings.md) · "
            "[进度](chapter3_planning/progress.md) · [网页版ChatGPT](https://chatgpt.com/)\n\n")
    handoff.write_text(text[:first]+"\n"+header+text[first:].lstrip())
    return result
def commit():
    paths=["implementation/rmbench/run_ablation.py","implementation/rmbench/report_m5_two_task_seeds.py","implementation/rmbench/publish_m5_two_task_seeds.py",
           "experiments/rmbench/m5_two_tasks_seeds12_20261201","experiments/rmbench/HANDOFF.md"]
    paths.extend(f"experiments/rmbench/{folder}/{name}" for folder in FOLDERS
                 for name in ["task_plan.md","findings.md","progress.md"])
    subprocess.run(["git","add","--",*paths],cwd=REPO,check=True)
    if subprocess.run(["git","diff","--cached","--quiet"],cwd=REPO).returncode:
        author=subprocess.check_output(["git","log","-1","--format=%an"],cwd=REPO,text=True).strip()
        email=subprocess.check_output(["git","log","-1","--format=%ae"],cwd=REPO,text=True).strip()
        subprocess.run(["git","-c","user.name="+author,"-c","user.email="+email,"commit","-m",
                        "Run original M5 on two weak tasks with training seeds1 and2"],cwd=REPO,check=True)
    return subprocess.check_output(["git","rev-parse","--short","HEAD"],cwd=REPO,text=True).strip()
def publish(credential,push):
    result=prepare();revision=commit()
    status={"time":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),"revision":revision,"pushed":False,
            "complete":result["complete"]}
    if push:
        env=os.environ.copy();env["GIT_TERMINAL_PROMPT"]="0"
        if credential:env["RMB_CREDENTIAL"]=credential
        helper='!f() { if [ "$1" = get ]; then printf "%s\\n" "$RMB_CREDENTIAL"; fi; }; f'
        command=["git","-c","credential.helper=","-c","credential.helper="+helper,
                 "-c","http.proxy=http://127.0.0.1:17890"]
        failure=None
        for attempt in range(3):
            try:
                subprocess.run([*command,"push","origin","HEAD:refs/heads/codex/latest"],
                               cwd=REPO,env=env,check=True,timeout=120)
                remote=subprocess.check_output([*command,"ls-remote","origin","refs/heads/codex/latest"],
                                                cwd=REPO,env=env,text=True,timeout=30).split()[0]
                status.update(pushed=True,remote_commit=remote);failure=None;break
            except (subprocess.CalledProcessError,subprocess.TimeoutExpired) as error:failure=type(error).__name__
        if failure:status["error"]=failure
    (EXP/"runtime/publication_status.json").write_text(json.dumps(status,indent=2)+"\n")
    print(json.dumps(status),flush=True)
    return result
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--push",action="store_true")
    parser.add_argument("--watch-campaign",type=int)
    args=parser.parse_args()
    credential=os.environ.pop("RMB_CREDENTIAL",None)
    if not args.watch_campaign:
        publish(credential,args.push);return
    from report_m5_two_task_seeds import completed_groups
    previous=set(completed_groups())
    startup_published=False
    waiter=subprocess.Popen(["tail","--pid="+str(args.watch_campaign),"-f","/dev/null","--sleep-interval=60"],
                            stdout=subprocess.DEVNULL)
    while True:
        try:waiter.wait(timeout=3600);break
        except subprocess.TimeoutExpired:
            current=set(completed_groups())
            startup=EXP/"runtime/startup_confirmation.json"
            confirmed=startup.exists() and len(json.loads(startup.read_text()))==4
            if current!=previous or confirmed and not startup_published:
                publish(credential,args.push);previous=current;startup_published|=confirmed
    publish(credential,args.push)
if __name__=="__main__":main()
