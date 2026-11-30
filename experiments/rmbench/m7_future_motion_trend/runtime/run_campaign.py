"""Detached M7 two-task campaign on one explicitly selected H200."""
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo
BASE=Path("/home/linzhenghong/project/rmbench_m0_m3")
EXP=BASE/"experiments/rmbench/m7_future_motion_trend"
CODE=BASE/"source/m7-future-motion/implementation/rmbench"
GPU="GPU-8667433d-39d2-34a0-76d0-b1d2d1a30314"
sys.path.insert(0,str(CODE))
from run_m4 import cards,compute_processes
def record(state,**fields):
    row={"time":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),"status":state,**fields}
    path=EXP/"runtime/supervisor_status.json"
    path.write_text(json.dumps(row,indent=2)+"\n")
    print(json.dumps(row),flush=True)
device={c.uuid:c for c in cards()}[GPU]
if compute_processes().get(GPU) or device.allocated_mib>128:
    raise RuntimeError("Selected H200 is no longer idle; no job was started")
validation=json.loads((EXP/"VALIDATION.json").read_text())
if not all(row["passed"] for row in validation.values()):
    raise RuntimeError("M7 validation did not pass")
env=os.environ.copy()
env.update(PYTHONNOUSERSITE="1",RMBENCH_ISOLATE_RENDER_GPU="1",OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
    PYTHONPATH=os.pathsep.join([str(CODE),str(BASE.parent/"coffee_dp_official/source/diffusion_policy"),
                               str(BASE.parent/"benchmark/RoboTwin/envs/curobo/src")]))
command=[sys.executable,"-u",str(CODE/"run_ablation.py"),"--queue",str(EXP/"queue.json"),
    "--rmbench",str(BASE/"source/RMBench"),"--gpu",GPU,"--train-slots","2","--eval-slots","2",
    "--trend-probes","--split-evaluations","--fill-idle-slots"]
with (EXP/"runtime/campaign.log").open("ab") as handle:
    child=subprocess.Popen(command,cwd=CODE.parent.parent,env=env,stdin=subprocess.DEVNULL,
                           stdout=handle,stderr=handle,start_new_session=True)
launch={"supervisor_pid":os.getpid(),"coordinator_pid":child.pid,"gpu_index":device.index,
        "gpu_uuid":GPU,"max_gpus":1,"slots":4,"training_slots":2,"evaluation_slots":2,
        "command":command,"scope":"M7 press_button and observe_and_pickup seed0 only",
        "deadline":None,"source":str(CODE)}
(EXP/"runtime/launch.json").write_text(json.dumps(launch,indent=2)+"\n")
record("running",**launch)
while True:
    try:
        code=child.wait(timeout=3600)
        break
    except subprocess.TimeoutExpired:
        query=subprocess.run(["nvidia-smi","--id="+GPU,
           "--query-gpu=index,memory.used,utilization.gpu","--format=csv,noheader"],capture_output=True,text=True)
        with (EXP/"runtime/hourly_status.jsonl").open("a") as handle:
            handle.write(json.dumps({"time":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                                    "gpu":query.stdout})+"\n")
        reporter=CODE/"report_m7.py"
        if reporter.exists():subprocess.run([sys.executable,str(reporter)],env=env,check=False)
record("completed" if code==0 else "stopped" if code in [75,130,-15] else "failed",
       exit_code=code,**launch)
reporter=CODE/"report_m7.py"
if reporter.exists():subprocess.run([sys.executable,str(reporter)],env=env,check=False)
