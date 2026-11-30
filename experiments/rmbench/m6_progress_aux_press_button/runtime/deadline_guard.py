"""Detached server-side deadline for only the two authorized experiment queues."""
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
import json,subprocess,time
PAIRS = [('/home/linzhenghong/project/rmbench_m0_m3/source/m5-goal-spatial-r3m/implementation/rmbench', '/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_seed0_rgb_corrected'), ('/home/linzhenghong/project/rmbench_m0_m3/source/m6-progress-aux/implementation/rmbench', '/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m6_progress_aux_press_button')]
ROOT = Path('/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m6_progress_aux_press_button/runtime')
PYTHON = '/home/linzhenghong/miniconda3/envs/coffee-dp/bin/python'
def save(state, **fields):
 data={"status":state,"time":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),**fields}
 (ROOT/"deadline_status.json").write_text(json.dumps(data,indent=2)+"\n")
 print(json.dumps(data),flush=True)
def wait_until(target):
 while (remaining:=target-time.time())>0:
  time.sleep(min(remaining,60))
save("armed",graceful_at="2026-11-30T07:27:00+08:00",force_at="2026-11-30T07:29:50+08:00",release_before="2026-11-30T07:30:00+08:00")
for stage,when in [("graceful","2026-11-30T07:27:00+08:00"),("force","2026-11-30T07:29:50+08:00")]:
 wait_until(datetime.fromisoformat(when).timestamp())
 results=[]
 for code,root in PAIRS:
  p=subprocess.run([PYTHON,str(Path(code)/"stop_campaign.py"),"--root",root,"--stage",stage],capture_output=True,text=True)
  results.append({"root":root,"returncode":p.returncode,"stdout":p.stdout,"stderr":p.stderr})
 save(stage,results=results)
save("deadline_stop_finished",release_before="2026-11-30T07:30:00+08:00")
