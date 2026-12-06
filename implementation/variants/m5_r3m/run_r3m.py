"""One experiment, one idle GPU, event-driven evaluation and a fixed Beijing deadline."""
import fcntl,json,math,os,signal,subprocess,sys,time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
from run_m4 import cards,compute_processes
from campaign_events import process_token,register_process
from report_r3m import main as report
BASE=Path("/home/linzhenghong/project/rmbench_m0_m3")
EXP=BASE/"experiments/rmbench/m5_r3m_press_button"
CODE=Path(__file__).resolve().parent
def write(path,obj):
    temp=path.with_suffix(".tmp");temp.write_text(json.dumps(obj,indent=2)+"\n");temp.replace(path)
def status(state,**fields):
    row={"time":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),"status":state,**fields}
    write(EXP/"runtime/supervisor_status.json",row);print(json.dumps(row),flush=True)
def start(script,args,log,env):
    with log.open("ab") as f:
        child=subprocess.Popen([sys.executable,"-u",str(CODE/script),*map(str,args)],
            cwd=CODE,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
    register_process(child.pid,script)
    return child
def stop_registered():
    path=EXP/"runtime/process_registry.json"
    rows=json.loads(path.read_text()) if path.exists() else []
    def alive(row):return process_token(row["pid"])==row["start_token"] and row["start_token"] is not None
    for row in rows:
        if alive(row):
            try:os.killpg(row["pid"],signal.SIGTERM)
            except ProcessLookupError:pass
    end=time.monotonic()+50
    while any(alive(r) for r in rows) and time.monotonic()<end:time.sleep(1)
    for row in rows:
        if alive(row):
            try:os.killpg(row["pid"],signal.SIGKILL)
            except ProcessLookupError:pass
    write(EXP/"runtime/stop_result.json",{"time":time.time(),"registered_pids":[r["pid"] for r in rows],
        "remaining_pids":[r["pid"] for r in rows if alive(r)],
        "resume_checkpoint_exists":(EXP/"checkpoints/M5/latest.pt").exists()})
def main():
    with (EXP/"runtime/supervisor.lock").open("a+") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        deadline=json.loads((EXP/"runtime/deadline.json").read_text())
        soft=datetime.fromisoformat(deadline["save_and_stop_at"]).timestamp()
        if time.time()>=soft:
            status("deadline_expired_without_start");report();return
        os.environ["RMB_PROCESS_REGISTRY"]=str(EXP/"runtime/process_registry.json")
        write(EXP/"runtime/controller.json",{"pid":os.getpid(),"start_token":process_token(os.getpid())})
        write(EXP/"runtime/process_registry.json",[])
        guardian=subprocess.Popen([sys.executable,str(CODE/"deadline_guard.py")],
            stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,start_new_session=True)
        write(EXP/"runtime/deadline_guard.json",{"pid":guardian.pid,"start_token":process_token(guardian.pid),
              "schedule":deadline,"controller_pid":os.getpid()})
        def terminate(*_):raise KeyboardInterrupt
        signal.signal(signal.SIGTERM,terminate);signal.signal(signal.SIGINT,terminate)
        env=os.environ.copy()
        env.update(PYTHONNOUSERSITE="1",RMBENCH_ISOLATE_RENDER_GPU="1",OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",CUDA_DEVICE_ORDER="PCI_BUS_ID",
            PYTHONPATH=os.pathsep.join([str(CODE),
                str(BASE.parent/"coffee_dp_official/source/diffusion_policy"),
                str(BASE.parent/"benchmark/RoboTwin/envs/curobo/src")]))
        state="failed"
        try:
            preflight=json.loads((EXP/"preflight.json").read_text())
            if not preflight["pass"]:raise RuntimeError("Requested pretraining checks did not pass")
            while True:
                busy=compute_processes()
                card=next((c for c in cards() if not busy.get(c.uuid) and c.allocated_mib<=128),None)
                if card is not None:break
                status("waiting_for_idle_gpu",deadline=deadline["stop_at"],gpu_count=0)
                report()
                time.sleep(max(0,min(3600,soft-time.time())))
                if time.time()>=soft:raise KeyboardInterrupt
            env["CUDA_VISIBLE_DEVICES"]=card.uuid
            write(EXP/"runtime/launch.json",{"gpu_index":card.index,"gpu_uuid":card.uuid,"render_pci":card.pci,
                "max_gpus":1,"max_processes":4,"model":"M5-R3M","task":"press_button","seed":0,"deadline":deadline})
            status("calibrating",gpu_index=card.index,gpu_uuid=card.uuid)
            cfg=json.loads((EXP/"configs/protocol.json").read_text())
            if "event_thresholds" not in cfg:
                child=start("calibrate.py",["--root",EXP,"--data",
                    BASE/"experiments/rmbench/m5_ablation_seeds/datasets/press_button/prepared","--device","cuda"],
                    EXP/"logs/calibration_cuda.log",env)
                if child.wait()!=0:raise RuntimeError("Original CUDA threshold calibration failed")
            status("starting",gpu_index=card.index,gpu_uuid=card.uuid)
            coordinator=start("run_ablation.py",["--queue",EXP/"queue.json","--rmbench",BASE/"source/RMBench",
                "--gpu",card.uuid,"--train-slots","1","--eval-slots","3","--split-evaluations","--fill-idle-slots"],
                EXP/"logs/campaign.log",env)
            startup_until=time.monotonic()+600
            while coordinator.poll() is None and time.monotonic()<startup_until:
                log=EXP/"logs/M5_train.log"
                entries=log.read_text().splitlines()[-30:] if log.exists() else []
                found=None
                for line in entries:
                    try:row=json.loads(line)
                    except ValueError:continue
                    if row.get("step",0)>0 and "ddpm_loss" in row:
                        if not all(math.isfinite(row[k]) for k in ["total_loss","ddpm_loss","goal_loss"]):
                            raise RuntimeError("Non-finite first training loss")
                        found=row;break
                if found:
                    write(EXP/"runtime/startup_confirmation.json",found)
                    status("running",gpu_index=card.index,gpu_uuid=card.uuid,first_valid_log=found)
                    report();break
                time.sleep(5)
            while True:
                try:
                    code=coordinator.wait(timeout=3600);break
                except subprocess.TimeoutExpired:
                    status("running",gpu_index=card.index,gpu_uuid=card.uuid)
                    report()
            if code:raise RuntimeError(f"Training/evaluation coordinator exited with {code}")
            state="completed"
        except KeyboardInterrupt:
            state="deadline_stopped" if time.time()>=soft else "user_stopped"
        except Exception as error:
            status("failed",error=str(error));raise
        finally:
            signal.signal(signal.SIGTERM,signal.SIG_IGN)
            stop_registered()
            if state!="failed":status(state,deadline=deadline["stop_at"])
            result=report()
            with (EXP/"progress.md").open("a") as f:
                f.write("\n"+datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
                    +" "+state+"；训练"+str(result["completed_training_epochs"])+"/250，未完成节点不计正式最佳。\n")
            write(EXP/"runtime/publication_pending.json",{"status":"pending","reason":"publish compact report and code through authorized GitHub channel",
                "experiment_complete":result["complete"]})
if __name__=="__main__":main()
