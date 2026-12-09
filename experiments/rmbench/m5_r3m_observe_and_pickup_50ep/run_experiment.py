"""Single GPU4: R3M calibration, 50 epochs, then four paired-batch evaluation shards."""
import os,json,signal,subprocess,sys,time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
BASE=Path('/home/linzhenghong/project/rmbench_m0_m3')
EXP=BASE/'experiments/rmbench/m5_r3m_observe_and_pickup_50ep'
CODE=BASE/'source/latest/implementation/variants/m5_r3m'
PY=Path('/home/linzhenghong/miniconda3/envs/coffee-dp/bin/python')
DATA=BASE/'experiments/rmbench/m5_ablation_seeds/datasets/observe_and_pickup/prepared'
TARGETS=BASE/'experiments/rmbench/m5_ablation_seeds/observe_and_pickup/annotations'
GPU='GPU-d80a5ad0-87dc-4bdf-4090-a6271693ec20'
PCI='00000000:9A:00.0'
RANGES=[(0,14),(14,26),(26,38),(38,50)]
children=[];stopped=False
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.new');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def state(phase,**extra):
    row={'time':now(),'phase':phase,'model':'M5-R3M','task':'observe_and_pickup','seed':0,'gpu_index':4,'gpu_uuid':GPU,'max_gpus':1,**extra}
    write(EXP/'runtime/status.json',row);print(json.dumps(row),flush=True)
def identity(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
    except OSError:return None
def register():
    write(EXP/'runtime/process_registry.json',[{'pid':p.pid,'start_token':identity(p.pid),'command':p.args} for p in children if p.poll() is None])
def stop(*_):
    global stopped
    stopped=True
    raise KeyboardInterrupt
signal.signal(signal.SIGTERM,stop);signal.signal(signal.SIGINT,stop)
env=os.environ.copy()
env.update(PYTHONNOUSERSITE='1',CUDA_VISIBLE_DEVICES=GPU,CUDA_DEVICE_ORDER='PCI_BUS_ID',
    RMBENCH_ISOLATE_RENDER_GPU='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
    PYTHONPATH=os.pathsep.join([str(CODE),str(BASE.parent/'coffee_dp_official/source/diffusion_policy'),
                              str(BASE.parent/'benchmark/RoboTwin/envs/curobo/src')]))
def launch(args,log):
    f=log.open('ab')
    try:p=subprocess.Popen([str(PY),'-u',*map(str,args)],cwd=CODE,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True)
    finally:f.close()
    children.append(p);register();return p
def wait(p):
    while True:
        try:return p.wait(timeout=3600)
        except subprocess.TimeoutExpired:state(current_phase,pid=p.pid,routine_check='hourly')
def compact():
    parent=EXP/'evaluation/M5/epoch_050';cases={}
    for a,b in RANGES:
        p=parent/f'shards/{a:02d}_{b:02d}/episodes.jsonl'
        if p.exists():
            for line in p.read_text().splitlines():
                if not line:continue
                r=json.loads(line)
                if r['episode_id'] in cases:raise RuntimeError('Duplicate episode id')
                cases[r['episode_id']]=r
    reset=json.loads((EXP/'reset_seeds.json').read_text())['seeds']
    if any(reset[i]!=r['seed'] for i,r in cases.items()):raise RuntimeError('Initial states differ')
    rows=[cases[i] for i in sorted(cases)];done=len(rows)==50 and sorted(cases)==list(range(50))
    summary={'time':now(),'model':'M5-R3M','task':'observe_and_pickup','epoch':50,'episodes':len(rows),
             'successes':sum(bool(r['success']) for r in rows),'complete':done,
             'success_rate':sum(bool(r['success']) for r in rows)/50 if done else None}
    write(parent/'summary.json',summary)
    (parent/'episodes.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    simple=[{k:r[k] for k in ['episode_id','seed','success','steps'] if k in r} for r in rows]
    (EXP/'per_episode_results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in simple))
    write(EXP/'RESULTS.json',summary);return summary
def report(outcome,error=None):
    result=compact()
    csv=EXP/'logs/M5_epochs.csv'
    trained=0
    if csv.exists():
        import csv as csvmod
        history=list(csvmod.DictReader(csv.open()));trained=int(history[-1]['epoch']) if history else 0
    lines=['# M5-R3M：观察后抓取50轮验证','',f'更新时间：{now()}；状态：{outcome}。','',
       f'训练{trained}/50轮；第50轮评测{result["episodes"]}/50，成功{result["successes"]}回合。','',
       'Seed0，从头训练50轮；复用原50示范、R3M空间目标与固定50个初态。在线视觉R3M初始化且端到端微调，其他M5推理模块保留。使用修复后identity RGB；原M5观察任务是旧range版本。50轮预算采用50轮余弦学习率日程，不能将与旧250轮训练中第50轮的差别全部归于初始化。','',
       '固定GPU4；一份训练完成后四个评测进程，仍为每批2环境。分片0–14、14–26、26–38、38–50都在原双环境批次边界，初态、噪声规则、官方控制、挡板和成功判定不变。','',
       '旧M5第50轮为1/50，250轮五节点最佳3/50，仅作历史参照。本轮只评50轮一个节点，不取五节点最佳。','',
       '按按钮M5-R3M与其他旧队列保持用户停止状态，本实验不读取它们的恢复请求。','',
       '[计划](task_plan.md) · [发现](findings.md) · [进度](progress.md) · [结果](RESULTS.json) · [逐回合表](per_episode_results.jsonl)']
    if result['complete']:lines.insert(5,f'完整成功率：{result["success_rate"]*100:.1f}%。')
    if error:lines+=['','错误：'+str(error)]
    (EXP/'REPORT.md').write_text('\n'.join(lines)+'\n');return result
current_phase='starting';error=None;outcome='failed'
try:
    write(EXP/'runtime/controller.json',{'pid':os.getpid(),'start_token':identity(os.getpid()),'time':now()})
    cfg=json.loads((EXP/'configs/protocol.json').read_text())
    if 'event_thresholds' not in cfg:
        current_phase='calibrating';state(current_phase)
        p=launch([CODE/'calibrate.py','--root',EXP,'--data',DATA,'--device','cuda'],EXP/'logs/calibration.log')
        if wait(p):raise RuntimeError('Calibration failed')
    current_phase='training';state(current_phase,training_processes=1,evaluation_processes=0)
    p=launch([CODE/'train.py','--root',EXP,'--data',DATA,'--model','M5','--goal-targets',TARGETS],EXP/'logs/training.log')
    if wait(p):raise RuntimeError('Training stopped or failed')
    completed=json.loads((EXP/'logs/M5_complete.json').read_text())
    if completed.get('epoch')!=50:raise RuntimeError('Training not complete')
    current_phase='evaluating';state(current_phase,training_processes=0,evaluation_processes=4)
    workers=[launch([CODE/'evaluate.py','--experiment',EXP,'--rmbench',BASE/'source/RMBench',
          '--data',DATA,'--render-pci',PCI,'--camera-shader','rt','rollout','--model','M5','--epoch','50',
          '--batch-size','2','--episode-range',a,b],EXP/f'logs/eval_050_{a:02d}_{b:02d}.log') for a,b in RANGES]
    for p in workers:
        if wait(p):raise RuntimeError('Evaluation worker failed; completed episodes preserved')
    result=report('completed')
    if not result['complete']:raise RuntimeError('Four workers ended without all 50 episodes')
    outcome='completed'
except KeyboardInterrupt:outcome='user_stopped'
except BaseException as exc:
    error=repr(exc)
    import traceback;traceback.print_exc()
finally:
    signal.signal(signal.SIGTERM,signal.SIG_IGN)
    for p in children:
        if p.poll() is None:
            try:os.killpg(p.pid,signal.SIGTERM)
            except ProcessLookupError:pass
    for p in children:
        if p.poll() is None:
            try:p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:os.killpg(p.pid,signal.SIGKILL)
                except ProcessLookupError:pass
    register();state(outcome,error=error,all_children_released=True)
    report(outcome,error)
    write(EXP/'runtime/publication_pending.json',{'time':now(),'state':outcome,'publish_report':True})
    with (EXP/'progress.md').open('a') as f:f.write('\n'+now()+' 本轮'+outcome+'，训练/评测子进程已释放；结果已保留。\n')
