"""Continue only the five trained M5-R3M checkpoints on one idle GPU, four workers."""
import fcntl,json,os,signal,subprocess,sys,time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
from run_m4 import cards,compute_processes
from report_r3m import main as report,collect
BASE=Path("/home/linzhenghong/project/rmbench_m0_m3")
EXP=BASE/"experiments/rmbench/m5_r3m_press_button"
CODE=Path(__file__).resolve().parent
RUN=EXP/"runtime/evaluation_resume_20261207"

def write(path,row):
    temp=path.with_suffix(".tmp");temp.write_text(json.dumps(row,indent=2)+"\n");temp.replace(path)

def identity(pid):
    try:
        values=Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()
        return values[19] if values[0]!="Z" else None
    except (FileNotFoundError,ProcessLookupError):return None

def current_registry():
    rows=[]
    for path in [RUN/"coordinator.json",RUN/"process_registry.json"]:
        if path.exists():
            value=json.loads(path.read_text());rows.extend(value if isinstance(value,list) else [value])
    return rows

def live(row):
    return row.get("start_token") is not None and identity(row["pid"])==row["start_token"]

def status(state,**extra):
    row={"time":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),"status":state,
         "phase":"evaluation_resume_20261207","max_gpus":1,"workers":4,
         "deadline":None,"stop_condition":"all five original 50-episode checkpoints complete",**extra}
    write(RUN/"status.json",row);write(EXP/"runtime/supervisor_status.json",row)
    print(json.dumps(row),flush=True)

def stop_own():
    rows=current_registry()
    for row in rows:
        if live(row):
            try:os.killpg(row["pid"],signal.SIGTERM)
            except ProcessLookupError:pass
    until=time.monotonic()+50
    while any(live(r) for r in rows) and time.monotonic()<until:time.sleep(1)
    for row in rows:
        if live(row):
            try:os.killpg(row["pid"],signal.SIGKILL)
            except ProcessLookupError:pass
    write(RUN/"stop_result.json",{"time":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
          "remaining_registered_pids":[r["pid"] for r in rows if live(r)]})

def inputs():
    cfg=json.loads((EXP/"configs/protocol.json").read_text())
    trained=json.loads((EXP/"logs/M5_complete.json").read_text())
    if (cfg["task"]!="press_button" or cfg["seed"]!=0 or trained!={"epoch":250,"updates":107500}
            or cfg["eval_epochs"]!=[50,100,150,200,250] or cfg["eval_episodes"]!=50):
        raise RuntimeError("Unexpected M5-R3M training or evaluation configuration")
    reset=json.loads(Path(cfg["shared_reset_seeds"]).read_text())
    if not reset["complete"] or len(reset["seeds"])!=50:raise RuntimeError("Fixed reset list is incomplete")
    for epoch in cfg["eval_epochs"]:
        if not (EXP/f"checkpoints/M5/epoch_{epoch:03d}.pt").is_file():
            raise FileNotFoundError(f"Trained checkpoint {epoch} is missing")
    saved=[]
    for node in collect(EXP):
        for row in node["cases"]:
            if reset["seeds"][row["episode_id"]]!=row["seed"]:raise RuntimeError("Saved reset differs")
            saved.append({"epoch":node["epoch"],"episode_id":row["episode_id"],"seed":row["seed"],"success":row["success"]})
    if not (RUN/"preserved_initial_cases.json").exists():write(RUN/"preserved_initial_cases.json",saved)
    return saved

def check_preserved():
    expected=json.loads((RUN/"preserved_initial_cases.json").read_text())
    actual={(n["epoch"],r["episode_id"]):(r["seed"],r["success"]) for n in collect(EXP) for r in n["cases"]}
    if any(actual.get((r["epoch"],r["episode_id"]))!=(r["seed"],r["success"]) for r in expected):
        raise RuntimeError("Previously completed evaluation cases were changed")

def main():
    RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/"controller.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(RUN/"controller.json",{"pid":os.getpid(),"start_token":identity(os.getpid())})
        def terminate(*_):raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,terminate);signal.signal(signal.SIGINT,terminate)
        outcome="failed";error=None
        try:
            before=inputs()
            if all(n["complete"] for n in collect(EXP)):
                outcome="completed";return
            while True:
                busy=compute_processes()
                card=next((c for c in cards() if not busy.get(c.uuid) and c.allocated_mib<=128),None)
                if card is not None:break
                status("evaluation_waiting_for_idle_gpu",completed_episodes=len(before),remaining_episodes=250-len(before))
                report()
                time.sleep(3600)
            env=os.environ.copy()
            env.update(PYTHONNOUSERSITE="1",RMBENCH_ISOLATE_RENDER_GPU="1",CUDA_DEVICE_ORDER="PCI_BUS_ID",
                CUDA_VISIBLE_DEVICES=card.uuid,RMB_PROCESS_REGISTRY=str(RUN/"process_registry.json"),
                OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                PYTHONPATH=os.pathsep.join([str(CODE),str(BASE.parent/"coffee_dp_official/source/diffusion_policy"),
                    str(BASE.parent/"benchmark/RoboTwin/envs/curobo/src")]))
            write(RUN/"process_registry.json",[])
            command=[sys.executable,"-u",str(CODE/"run_ablation.py"),"--queue",str(RUN/"queue.json"),
                "--rmbench",str(BASE/"source/RMBench"),"--gpu",card.uuid,
                "--train-slots","0","--eval-slots","4","--split-evaluations"]
            offsets={p.name:p.stat().st_size for p in (EXP/"logs").glob("M5_eval*.log")}
            with (RUN/"logs/campaign.log").open("ab") as log:
                child=subprocess.Popen(command,cwd=CODE,env=env,stdin=subprocess.DEVNULL,
                    stdout=log,stderr=log,start_new_session=True)
            write(RUN/"coordinator.json",{"pid":child.pid,"start_token":identity(child.pid)})
            launch={"gpu_index":card.index,"gpu_uuid":card.uuid,"render_pci":card.pci,"max_gpus":1,
                    "evaluation_workers":4,"training_workers":0,"batch_size":2,"command":command,
                    "initial_completed_episodes":len(before),"deadline":None}
            write(RUN/"launch.json",launch)
            status("evaluation_starting",**launch)
            # Confirm actual simulator steps once, then ordinary status checks are hourly.
            until=time.monotonic()+600
            ready={}
            while child.poll() is None and time.monotonic()<until:
                path=RUN/"process_registry.json"
                registered=json.loads(path.read_text()) if path.exists() else []
                for row in registered:
                    if row["pid"] in ready or not live(row):continue
                    log=EXP/"logs"/(row["kind"]+".log")
                    if log.exists():
                        with log.open("rb") as source:
                            source.seek(max(offsets.get(log.name,0),log.stat().st_size-5000))
                            tail=source.read().decode(errors="replace")
                    else:
                        tail=""
                    if "step:" in tail:
                        ready[row["pid"]]={"pid":row["pid"],"job":row["kind"],"simulator_steps_observed":True}
                if len(ready)>=4:
                    write(RUN/"startup_confirmation.json",list(ready.values()))
                    status("evaluation_running",startup_confirmed_workers=len(ready),**launch);report();break
                time.sleep(5)
            if len(ready)<4:
                write(RUN/"startup_confirmation.json",list(ready.values()))
                status("evaluation_running",startup_confirmed_workers=len(ready),**launch)
                report()
            while True:
                try:
                    result=child.wait(timeout=3600);break
                except subprocess.TimeoutExpired:
                    check_preserved()
                    query=subprocess.run(["nvidia-smi","--id="+card.uuid,
                        "--query-gpu=index,memory.used,utilization.gpu","--format=csv,noheader"],
                        capture_output=True,text=True)
                    status("evaluation_running",gpu_index=card.index,gpu_uuid=card.uuid,gpu_snapshot=query.stdout.strip())
                    report()
            if result:raise RuntimeError(f"Evaluation dispatcher exited with {result}; inspect campaign log")
            check_preserved()
            if not all(n["complete"] for n in collect(EXP)):raise RuntimeError("Dispatcher ended before all five checkpoints completed")
            outcome="completed"
        except KeyboardInterrupt:
            outcome="user_stopped"
        except Exception as exc:
            error=repr(exc);raise
        finally:
            signal.signal(signal.SIGTERM,signal.SIG_IGN)
            stop_own()
            status("evaluation_"+outcome,error=error)
            result=report()
            record={"time":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),"status":outcome,
                    "completed_episodes":result["completed_evaluation_episodes"],"complete_eval_nodes":result["completed_eval_nodes"],
                    "experiment_complete":result["complete"],"error":error,"gpu_released":not any(live(r) for r in current_registry())}
            write(RUN/"finish.json",record)
            with (EXP/"progress.md").open("a") as f:
                f.write("\n"+record["time"]+" 纯评测"+outcome+"；完成"+str(record["completed_episodes"])+"/250回合，"
                        +str(record["complete_eval_nodes"])+"/5节点，已释放本实验GPU进程。\n")
            write(EXP/"runtime/publication_pending.json",{"status":"evaluation_result_ready","run":str(RUN),"complete":result["complete"]})
if __name__=="__main__":main()
