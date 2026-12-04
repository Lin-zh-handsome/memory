"""Server-side stop for this experiment queue; independent of the client connection."""
from datetime import datetime
import json,subprocess,time
from pathlib import Path
from zoneinfo import ZoneInfo
ROOT=Path("/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m7_future_motion_trend")
CODE=Path("/home/linzhenghong/project/rmbench_m0_m3/source/m7-future-motion/implementation/rmbench")
PYTHON="/home/linzhenghong/miniconda3/envs/coffee-dp/bin/python"
schedule=json.loads((ROOT/"logs/stop_schedule.json").read_text())
def save(status,**extra):
 row={"time":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),"status":status,**schedule,**extra}
 (ROOT/"runtime/deadline_status.json").write_text(json.dumps(row,indent=2)+"\n")
 print(json.dumps(row),flush=True)
def wait_until(when):
 while (left:=datetime.fromisoformat(when).timestamp()-time.time())>0:
  time.sleep(min(left,60))
save("armed")
for stage in ["graceful","force"]:
 wait_until(schedule[stage+"_at"])
 result=subprocess.run([PYTHON,str(CODE/"stop_campaign.py"),"--root",str(ROOT),"--stage",stage],
                       capture_output=True,text=True)
 save(stage,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr)
save("deadline_stop_finished")
