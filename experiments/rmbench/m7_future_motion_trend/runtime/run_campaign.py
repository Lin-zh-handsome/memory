"""M7 two-GPU resume; each selected GPU has at most four independent jobs."""
from datetime import datetime
import json,os,subprocess,sys
from pathlib import Path
from zoneinfo import ZoneInfo
BASE=Path("/home/linzhenghong/project/rmbench_m0_m3")
EXP=BASE/"experiments/rmbench/m7_future_motion_trend"
CODE=BASE/"source/m7-future-motion/implementation/rmbench"
GPU7="GPU-66d3f503-bf4f-56dd-bb79-74ca7cda66e5"
GPU_SECOND="GPU-fbb77757-29c8-2e42-5ce7-daccc1d85b0a"
GPUS=[GPU7,GPU_SECOND]
sys.path.insert(0,str(CODE))
from run_m4 import cards,compute_processes
def record(state,**fields):
 row={"time":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),"status":state,**fields}
 (EXP/"runtime/supervisor_status.json").write_text(json.dumps(row,indent=2)+"\n")
 print(json.dumps(row),flush=True)
device={c.uuid:c for c in cards()}
adoption=EXP/"runtime/adopt_gpu7.json"
adopted=json.loads(adoption.read_text())
expected={row["pid"] for row in adopted}
busy=compute_processes()
if any(os.getpgid(pid) not in expected for pid in busy.get(GPU7,())):
 raise RuntimeError("GPU7 has a foreign job; existing jobs were not restarted")
if busy.get(GPU_SECOND) or device[GPU_SECOND].allocated_mib>128:
 raise RuntimeError("Replacement GPU is no longer idle")
if datetime.now(ZoneInfo("Asia/Shanghai"))>=datetime.fromisoformat("2026-12-01T07:27:00+08:00"):
 raise RuntimeError("The stopping window has arrived")
env=os.environ.copy()
env.update(PYTHONNOUSERSITE="1",RMBENCH_ISOLATE_RENDER_GPU="1",OMP_NUM_THREADS="1",
 MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
 PYTHONPATH=os.pathsep.join([str(CODE),str(BASE.parent/"coffee_dp_official/source/diffusion_policy"),
                            str(BASE.parent/"benchmark/RoboTwin/envs/curobo/src")]))
command=[sys.executable,"-u",str(CODE/"run_ablation.py"),"--queue",str(EXP/"queue.json"),
 "--rmbench",str(BASE/"source/RMBench"),"--gpu",*GPUS,"--adopt-jobs",str(adoption),
 "--train-slots","1","--eval-slots","3","--trend-probes","--split-evaluations"]
with (EXP/"runtime/campaign.log").open("ab") as handle:
 child=subprocess.Popen(command,cwd=CODE.parent.parent,env=env,stdin=subprocess.DEVNULL,
                        stdout=handle,stderr=handle,start_new_session=True)
launch={"supervisor_pid":os.getpid(),"coordinator_pid":child.pid,
 "gpu_indices":[device[u].index for u in GPUS],"gpu_uuids":GPUS,"adopted_job_pids":sorted(expected),"max_gpus":2,
 "slots_per_gpu":4,"max_total_slots":8,"training_slots_per_gpu":1,"evaluation_slots_per_gpu":3,
 "command":command,"scope":"M7 two-task seed0; existing M5 button baseline evaluation only",
 "deadline":"2026-12-01T07:30:00+08:00","source":str(CODE)}
(EXP/"runtime/launch.json").write_text(json.dumps(launch,indent=2)+"\n")
record("running",**launch)
while True:
 try:
  status=child.wait(timeout=3600)
  break
 except subprocess.TimeoutExpired:
  query=subprocess.run(["nvidia-smi","--id="+",".join(GPUS),
       "--query-gpu=index,memory.used,utilization.gpu","--format=csv,noheader"],capture_output=True,text=True)
  with (EXP/"runtime/hourly_status.jsonl").open("a") as handle:
   handle.write(json.dumps({"time":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                            "gpu":query.stdout})+"\n")
  subprocess.run([sys.executable,str(CODE/"report_m7.py")],env=env,check=False)
record("completed" if status==0 else "stopped" if status in [75,130,-15,-2] else "failed",
       exit_code=status,**launch)
subprocess.run([sys.executable,str(CODE/"report_m7.py")],env=env,check=False)
