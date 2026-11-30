"""Two-card, four-slot dispatcher; M5 workers retain their original source/config."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from zoneinfo import ZoneInfo
from run_ablation import jobs, complete, evaluation_done, train_marker
from run_m4 import cards, compute_processes, isolated_render_command

BASE=Path("/home/linzhenghong/project/rmbench_m0_m3")
OLD=BASE/"source/m5-goal-spatial-r3m/implementation/rmbench"
NEW=Path(__file__).resolve().parent
GRACE=datetime.fromisoformat("2026-11-30T07:27:00+08:00").timestamp()
ZONE=ZoneInfo("Asia/Shanghai")

def active(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False

def key(job):
    return (job["kind"],job["root"],job["model"],job["epoch"],tuple(job["span"]) if job["span"] else None)

def spec_of(job):
    return SimpleNamespace(root=Path(job["root"]),model=job["model"])

def done(job):
    spec=spec_of(job)
    if job["kind"]=="train":
        return complete(train_marker(spec),epoch=250)
    if job["kind"]=="probe":
        return complete(spec.root/f"analysis/progress_epoch_{job['epoch']:03d}.json",complete=True)
    return evaluation_done(spec,job["epoch"],tuple(job["span"]) if job["span"] else None)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--queue",type=Path,required=True)
    parser.add_argument("--m5-queue",type=Path,required=True)
    parser.add_argument("--gpu",nargs=2,required=True)
    args=parser.parse_args()
    root=args.queue.parent
    runtime=root/"runtime"
    running=json.loads((runtime/"dual_adopted.json").read_text())
    failures={}
    children={}
    stopping=False
    def stop(*_):
        nonlocal stopping
        stopping=True
    signal.signal(signal.SIGTERM,stop)
    signal.signal(signal.SIGINT,stop)
    def record(event,**fields):
        row={"time":datetime.now(ZONE).isoformat(),"event":event,**fields}
        print(json.dumps(row),flush=True)
        (runtime/"dual_status.json").write_text(json.dumps(
            {"time":row["time"],"status":"stopping" if stopping else "running",
             "max_slots_per_gpu":4,"jobs":running},indent=2)+"\n")
    def specs(path):
        return [SimpleNamespace(**{**s,"root":Path(s["root"])})
                for s in json.loads(path.read_text())["jobs"]]
    def candidates():
        result=[]
        for queue in [args.queue,args.m5_queue]:
            pool=specs(queue)
            for kind,spec,epoch,span in jobs(pool,True):
                result.append({"kind":kind,"root":str(spec.root),"data":str(spec.data),
                               "targets":str(spec.targets),"model":spec.model,"epoch":epoch,
                               "span":list(span) if span else None})
            if queue==args.queue:
                for spec in pool:
                    for epoch in [50,100,150,200,250]:
                        if (spec.root/f"checkpoints/M6/epoch_{epoch:03d}.pt").is_file() and not complete(
                            spec.root/f"analysis/progress_epoch_{epoch:03d}.json",complete=True):
                            result.append({"kind":"probe","root":str(spec.root),"data":str(spec.data),
                                           "targets":str(spec.targets),"model":"M6","epoch":epoch,"span":None})
        return result
    def launch(job,card):
        code=OLD if job["model"]=="M5" else NEW
        runroot=Path(job["root"])
        if job["kind"]=="train":
            script="train.py";flags=["--root",runroot,"--data",job["data"],"--model",job["model"],
                                    "--goal-targets",job["targets"]]
            name=f"{job['model']}_train"
        elif job["kind"]=="probe":
            script="progress_probe.py";flags=["--experiment",runroot,"--data",job["data"],
                                              "--goal-targets",job["targets"],"--epoch",job["epoch"]]
            name=f"M6_progress_{job['epoch']:03d}"
        else:
            script="evaluate.py";flags=["--experiment",runroot,"--rmbench",BASE/"source/RMBench",
                 "--data",job["data"],"--render-pci",card.pci,"--camera-shader","rt","rollout",
                 "--model",job["model"],"--epoch",job["epoch"],"--batch-size",2,
                 "--episode-range",*job["span"]]
            name=f"{job['model']}_eval_{job['epoch']:03d}_{job['span'][0]:02d}_{job['span'][1]:02d}"
        cmd=[sys.executable,"-u",str(code/script),*map(str,flags)]
        env={**os.environ,"CUDA_DEVICE_ORDER":"PCI_BUS_ID","CUDA_VISIBLE_DEVICES":card.uuid,
             "PYTHONNOUSERSITE":"1","OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1",
             "PYTHONPATH":os.pathsep.join([str(code),str(BASE.parent/"coffee_dp_official/source/diffusion_policy"),
                         str(BASE.parent/"benchmark/RoboTwin/envs/curobo/src")])}
        if script=="evaluate.py":
            cmd=isolated_render_command(cmd,card)
        with (runroot/"logs"/(name+".log")).open("ab") as handle:
            child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=handle,stderr=handle,
                                   env=env,cwd=code.parent.parent,start_new_session=True)
        children[child.pid]=child
        job.update(pid=child.pid,gpu=card.uuid,adopted=False)
        running.append(job)
        record("started",job=job)
    record("adopted",count=len(running))
    last_hour=time.monotonic()
    try:
        while True:
            for job in list(running):
                child=children.get(job["pid"])
                exited=child.poll() is not None if child else not active(job["pid"])
                if exited:
                    running.remove(job)
                    succeeded=done(job)
                    if not succeeded:
                        failures[key(job)]=failures.get(key(job),0)+1
                    record("job_exit",job=job,complete=succeeded)
            if stopping or time.time()>=GRACE:
                stopping=True
                break
            used={key(job) for job in running}
            pending=[j for j in candidates() if key(j) not in used and failures.get(key(j),0)<2]
            if not pending and not running:
                record("completed")
                break
            for uuid in args.gpu:
                while sum(j["gpu"]==uuid for j in running)<4:
                    available=[j for j in pending if j["kind"]!="train" or
                               (j["model"]=="M6" and uuid==args.gpu[0]) or
                               (j["model"]=="M5" and uuid==args.gpu[1])]
                    if not available:break
                    preferred="M6" if uuid==args.gpu[0] else "M5"
                    available.sort(key=lambda j:(j["model"]!=preferred,
                                   {"train":0,"eval":1,"probe":2}[j["kind"]],j["epoch"]))
                    device={c.uuid:c for c in cards()}[uuid]
                    busy=compute_processes().get(uuid,())
                    our_groups={j["pid"] for j in running if j["gpu"]==uuid}
                    foreign=False
                    for pid in busy:
                        try:
                            if os.getpgid(pid) not in our_groups:foreign=True
                        except ProcessLookupError:pass
                    if foreign or device.free_mib<24000:break
                    job=available[0]
                    pending.remove(job)
                    launch(job,device)
            if time.monotonic()-last_hour>=3600:
                record("hourly")
                reporter=NEW/"report_m6_progress.py"
                if reporter.exists():subprocess.run([sys.executable,str(reporter),"--root",str(root)],check=False)
                last_hour=time.monotonic()
            time.sleep(15)
    finally:
        # Child groups belong only to this adopted/started experiment list.
        for job in running:
            try:
                if job["kind"]=="eval":os.killpg(job["pid"],signal.SIGTERM)
                else:os.kill(job["pid"],signal.SIGTERM)
            except ProcessLookupError:pass
        until=time.monotonic()+90
        while any(active(j["pid"]) for j in running) and time.monotonic()<until:
            time.sleep(2)
        record("stopped",remaining=[j for j in running if active(j["pid"])])
        reporter=NEW/"report_m6_progress.py"
        if reporter.exists():subprocess.run([sys.executable,str(reporter),"--root",str(root)],check=False)

if __name__=="__main__":
    main()
