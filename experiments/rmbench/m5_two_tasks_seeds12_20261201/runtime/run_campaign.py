"""Detached M5 two-task seed1/seed2 campaign, up to two idle H200 cards."""
from datetime import datetime
import json,os,subprocess,sys,time,math
from pathlib import Path
from zoneinfo import ZoneInfo
BASE=Path("/home/linzhenghong/project/rmbench_m0_m3")
EXP=BASE/"experiments/rmbench/m5_two_tasks_seeds12_20261201"
CODE=BASE/"source/m5-goal-spatial-r3m/implementation/rmbench"
REPORT_CODE=BASE/"source/m5-two-task-seeds12/implementation/rmbench/report_m5_two_task_seeds.py"
sys.path.insert(0,str(CODE))
from run_m4 import cards,compute_processes
def record(state,**fields):
 row={"time":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),"status":state,**fields}
 (EXP/"runtime/supervisor_status.json").write_text(json.dumps(row,indent=2)+"\n")
 print(json.dumps(row),flush=True)
first_check=datetime.fromisoformat("2026-12-01T17:49:41+08:00").timestamp()
record("waiting_for_gpu",controller_pid=os.getpid(),next_check="2026-12-01T17:49:41+08:00",
       scope="four M5 seed1/2 runs; no training started",max_gpus=2,deadline=None)
while time.time()<first_check:
 time.sleep(min(60,first_check-time.time()))
while True:
 busy=compute_processes()
 available=[c for c in cards() if not busy.get(c.uuid) and c.allocated_mib<=128]
 available.sort(key=lambda c:c.index,reverse=True)
 devices=available[:2]
 if devices:break
 record("waiting_for_gpu",controller_pid=os.getpid(),max_gpus=2,
        next_check=datetime.fromtimestamp(time.time()+3600,ZoneInfo("Asia/Shanghai")).isoformat(),
        scope="four M5 seed1/2 runs; no training started",deadline=None)
 time.sleep(3600)
env=os.environ.copy()
env.update(PYTHONNOUSERSITE="1",RMBENCH_ISOLATE_RENDER_GPU="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
 OPENBLAS_NUM_THREADS="1",PYTHONPATH=os.pathsep.join([str(CODE),
 str(BASE.parent/"coffee_dp_official/source/diffusion_policy"),
 str(BASE.parent/"benchmark/RoboTwin/envs/curobo/src")]))
command=[sys.executable,"-u",str(CODE/"run_ablation.py"),"--queue",str(EXP/"queue.json"),
 "--rmbench",str(BASE/"source/RMBench"),"--gpu",*[c.uuid for c in devices],
 "--train-slots","2","--eval-slots","2","--split-evaluations"]
if len(devices)==1:command.append("--fill-idle-slots")
with (EXP/"runtime/campaign.log").open("ab") as output:
 child=subprocess.Popen(command,cwd=CODE.parent.parent,env=env,stdin=subprocess.DEVNULL,
                        stdout=output,stderr=output,start_new_session=True)
launch={"supervisor_pid":os.getpid(),"coordinator_pid":child.pid,"gpu_indices":[c.index for c in devices],
 "gpu_uuids":[c.uuid for c in devices],"max_gpus":2,"slots_per_gpu":4,"command":command,
 "scope":"M5 press_button and observe_and_pickup training seeds1/2 only","deadline":None,
 "source":str(CODE)}
(EXP/"runtime/launch.json").write_text(json.dumps(launch,indent=2)+"\n")
record("starting",**launch)
startup={}
jobs=json.loads((EXP/"queue.json").read_text())["jobs"]
until=time.monotonic()+600
while len(startup)<len(jobs):
 for job in jobs:
  root=Path(job["root"])
  log=root/"logs/M5_train.log"
  if str(root) in startup or not log.exists():continue
  for line in log.read_text().splitlines()[-50:]:
   try:row=json.loads(line)
   except ValueError:continue
   if row.get("step",0)>0 and "ddpm_loss" in row:
    if not all(math.isfinite(row[k]) for k in ["total_loss","ddpm_loss","goal_loss"]):
     raise RuntimeError("Non-finite first training loss")
    startup[str(root)]={k:row[k] for k in ["epoch","step","total_loss","ddpm_loss","goal_loss"]}
    break
 if len(startup)==len(jobs):break
 if child.poll() is not None:raise RuntimeError("Coordinator ended during startup")
 if time.monotonic()>until:
  record("startup_pending",confirmed=len(startup),expected=len(jobs),**launch)
  break
 time.sleep(5)
(EXP/"runtime/startup_confirmation.json").write_text(json.dumps(startup,indent=2)+"\n")
record("running",startup_confirmed=len(startup),**launch)
while True:
 try:
  status=child.wait(timeout=3600)
  break
 except subprocess.TimeoutExpired:
  query=subprocess.run(["nvidia-smi","--id="+",".join(c.uuid for c in devices),
       "--query-gpu=index,memory.used,utilization.gpu","--format=csv,noheader"],capture_output=True,text=True)
  with (EXP/"runtime/hourly_status.jsonl").open("a") as output:
   output.write(json.dumps({"time":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),"gpu":query.stdout})+"\n")
  if REPORT_CODE.exists():subprocess.run([sys.executable,str(REPORT_CODE)],env=env,check=False)
record("completed" if status==0 else "stopped" if status in [75,130,-15,-2] else "failed",
       exit_code=status,**launch)
if REPORT_CODE.exists():subprocess.run([sys.executable,str(REPORT_CODE)],env=env,check=False)
