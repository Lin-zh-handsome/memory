"""Server-side deadline, independent of SSH and the controller's progress."""
import json,os,signal,sys,time
from pathlib import Path
from datetime import datetime
EXP=Path("/home/linzhenghong/project/rmbench_m0_m3/experiments/rmbench/m5_r3m_press_button")
def token(pid):
    try:
        values=Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()
        return values[19] if values[0]!="Z" else None
    except (FileNotFoundError,ProcessLookupError):return None
def valid(row):return token(row["pid"])==row["start_token"] and row["start_token"] is not None
def signal_group(row,sig):
    if valid(row):
        try:os.killpg(row["pid"],sig)
        except ProcessLookupError:pass
def jobs():
    p=EXP/"runtime/process_registry.json"
    return json.loads(p.read_text()) if p.exists() else []
def main():
    parent=json.loads((EXP/"runtime/controller.json").read_text())
    schedule=json.loads((EXP/"runtime/deadline.json").read_text())
    soft=datetime.fromisoformat(schedule["save_and_stop_at"]).timestamp()
    hard=datetime.fromisoformat(schedule["stop_at"]).timestamp()
    # This server's Python lacks os.pidfd_open. Poll only the controller PID;
    # GPU/status checks remain hourly in the controller.
    while valid(parent) and time.time()<soft:
        time.sleep(min(60,max(0,soft-time.time())))
    if not valid(parent):
        for row in jobs():signal_group(row,signal.SIGTERM)
        end=min(hard,time.time()+50)
        while any(valid(r) for r in jobs()) and time.time()<end:time.sleep(1)
    else:
        try:os.kill(parent["pid"],signal.SIGTERM)
        except ProcessLookupError:pass
        while valid(parent) and time.time()<hard:
            time.sleep(min(1,max(0,hard-time.time())))
    remaining=[r for r in jobs() if valid(r)]
    for row in remaining:signal_group(row,signal.SIGKILL)
    if valid(parent):signal_group(parent,signal.SIGKILL)
    record={"finished_at":time.time(),"deadline":schedule["stop_at"],
            "hard_killed_registered_jobs":[r["pid"] for r in remaining],"controller_exited":not valid(parent)}
    (EXP/"runtime/deadline_guard_result.json").write_text(json.dumps(record,indent=2)+"\n")
if __name__=="__main__":main()
