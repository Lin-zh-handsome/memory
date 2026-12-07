"""Read compact server artifacts for publication through the connected GitHub tool."""
import json,subprocess,sys
from pathlib import Path
BASE=Path("/home/linzhenghong/project/rmbench_m0_m3")
REPO=BASE/"source/latest"
EXP=BASE/"experiments/rmbench/m5_r3m_press_button"
def payload():
    variant=REPO/"implementation/variants/m5_r3m"
    trees=subprocess.check_output(["git","ls-tree","-r","HEAD","implementation/rmbench"],cwd=REPO,text=True)
    previous={}
    for line in trees.splitlines():
        info,name=line.split("\t");previous[Path(name).name]=info.split()[2]
    files=[REPO/"AGENT_HANDOFF.md"]
    files+=sorted(variant.glob("*.py"))
    files+=[REPO/"experiments/rmbench/chapter3_planning"/name for name in ["task_plan.md","findings.md","progress.md"]]
    files+=[p for p in EXP.glob("*") if p.is_file() and p.suffix in [".md",".json",".csv"]]
    files+=sorted((EXP/"configs").glob("*.json"))
    files+=sorted((EXP/"runtime").glob("*.json"))
    files+=sorted((EXP/"runtime/evaluation_resume_20261207").glob("**/*.json"))
    files+=[p for p in (EXP/"runtime/evaluation_resume_20261207").glob("**/*.log") if p.is_file()]
    files+=sorted((EXP/"logs").glob("*.csv"))
    files+=sorted((EXP/"logs").glob("*complete.json"))
    files+=sorted((EXP/"logs").glob("training_summary.jsonl"))
    files+=[p for p in [EXP/"logs/campaign.log",EXP/"runtime/supervisor.log"] if p.exists()]
    files+=sorted((EXP/"evaluation").glob("M5/epoch_*/shards/*/summary.json"))
    files+=sorted((EXP/"evaluation").glob("M5/epoch_*/shards/*/evaluation_protocol.json"))
    files+=sorted((EXP/"evaluation").glob("M5/epoch_*/summary.json"))
    files+=sorted((EXP/"evaluation").glob("M5/epoch_*/evaluation_protocol.json"))
    elements=[]
    for p in files:
        if p.is_relative_to(EXP):
            relative=Path("experiments/rmbench/m5_r3m_press_button")/p.relative_to(EXP)
        else:relative=p.relative_to(REPO)
        entry={"path":str(relative),"mode":"100644","type":"blob"}
        original=REPO/"implementation/rmbench"/p.name
        if p.parent==variant and p.name in previous and p.read_bytes()==original.read_bytes():
            entry["sha"]=previous[p.name]
        else:entry["content"]=p.read_text()
        elements.append(entry)
    episodes=EXP/"per_episode_results.jsonl"
    if episodes.exists():
        compact=[]
        wanted=["model_name","epoch","episode_id","seed","success","steps","first_confirm_counts",
                "target_counts","first_confirm_correct","over_press","under_press"]
        for line in episodes.read_text().splitlines():
            if line:
                r=json.loads(line);compact.append({k:r[k] for k in wanted if k in r})
        elements.append({"path":"experiments/rmbench/m5_r3m_press_button/per_episode_results.jsonl",
            "mode":"100644","type":"blob","content":"".join(json.dumps(r)+"\n" for r in compact)})
    return elements
def groups():
    out=[];group=[];size=0
    for entry in payload():
        length=len(json.dumps(entry))
        if group and size+length>18000:out.append(group);group=[];size=0
        group.append(entry);size+=length
    if group:out.append(group)
    return out
if __name__=="__main__":
    data=groups()
    if len(sys.argv)>1:print(json.dumps(data[int(sys.argv[1])]))
    else:print(json.dumps({"groups":len(data),"entries":sum(map(len,data)),
                         "group_sizes":[len(json.dumps(g)) for g in data]}))
