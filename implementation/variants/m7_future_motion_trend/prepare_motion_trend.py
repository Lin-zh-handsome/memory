"""Prepare matched M7 configurations and audit the fixed 128-step label window."""
import json
from pathlib import Path
import numpy as np
from data import EpisodeDataset
from motion_trend_targets import MotionTrendTargets

BASE=Path("/home/linzhenghong/project/rmbench_m0_m3")
EXP=BASE/"experiments/rmbench/m7_future_motion_trend"
REFERENCES={
    "press_button":BASE/"experiments/rmbench/m5_seed0_rgb_corrected/press_button/seed0",
    "observe_and_pickup":BASE/"experiments/rmbench/m5_ablation_seeds/observe_and_pickup/seed0",
}
def main():
    jobs=json.loads((EXP/"source_jobs.json").read_text())
    audits={}
    queued=[]
    for task,source in jobs.items():
        root=EXP/task/"seed0"
        for folder in ["configs","logs","checkpoints","evaluation","analysis"]:
            (root/folder).mkdir(parents=True,exist_ok=True)
        reference=REFERENCES[task]
        cfg=json.loads((reference/"configs/protocol.json").read_text())
        dataset=EpisodeDataset(source["data"])
        targets=MotionTrendTargets(dataset,128)
        cfg["models"]=["M7"]
        cfg["trend_aux"]={"weight":0.02,"warmup_epochs":10,"horizon":128,
                           "normalization":"training-only per-dimension delta std",
                           "target_source":"expert joint/gripper states; no event/count labels"}
        (root/"configs/protocol.json").write_text(json.dumps(cfg,indent=2)+"\n")
        (root/"configs/trend_scale.json").write_text(json.dumps(targets.statistics,indent=2)+"\n")
        (root/"configs/reference_M5_protocol.json").write_text((reference/"configs/protocol.json").read_text())
        (root/"configs/reference_M5_model.json").write_text((reference/"configs/M5.json").read_text())
        (root/"configs/reset_seeds.json").write_text(Path(cfg["shared_reset_seeds"]).read_text())
        queued.append({**source,"root":str(root),"model":"M7","reference_M5":str(reference)})
        event_data=json.loads((Path(source["targets"])/"events.json").read_text())["events"]
        boundary_events={int(ep["id"]):[] for ep in dataset.episodes}
        for event in event_data:
            boundary_events[event["episode_id"]].append(event)
        total_anchors=valid_steps=goal_independent_samples=phase_crossings=repeat_crossings=0
        action_alignment_error=reconstruction_error=0.0
        initial=[]
        for ep in dataset.episodes:
            eid,length=int(ep["id"]),int(ep["steps"])
            q=np.asarray(dataset._load(eid,"state"))
            actions=np.asarray(dataset._load(eid,"action"))
            action_alignment_error=max(action_alignment_error,float(np.max(np.abs(actions[:-1]-q[1:]))))
            count=dataset._anchor_count(length,cfg["horizon"],cfg["n_action_steps"])
            total_anchors+=count
            boundaries=sorted(boundary_events[eid],key=lambda e:e["end_frame"])
            transitions=[];after_repeats=[]
            for i,event in enumerate(boundaries[:-1]):
                desc=event.get("description","")
                if desc!=boundaries[i+1].get("description",""):
                    transitions.append(event["end_frame"])
                    if i>0 and desc==boundaries[i-1].get("description",""):
                        after_repeats.append(event["end_frame"])
            for start in range(0,count,64):
                stop=min(start+64,count)
                data=targets.batch(eid,start,stop)
                values=data["trend_target"].numpy()
                mask=data["trend_valid_mask"].numpy()
                assert np.all(mask[:,0])
                goal_independent_samples+=len(mask)
                valid_steps+=int(mask.sum())
                for offset,t in enumerate(range(start,stop)):
                    n=int(mask[offset].sum())
                    rebuilt=q[t]+np.cumsum(values[offset,:n]*targets.scale,axis=0)
                    reconstruction_error=max(reconstruction_error,float(np.max(np.abs(rebuilt-q[t+1:t+n+1]))))
                    right=min(t+128,length-1)
                    phase_crossings+=any(t<b<=right for b in transitions)
                    repeat_crossings+=any(t<b<=right for b in after_repeats)
            first=targets.batch(eid,0,1)
            initial.append({"id":eid,"q":q[0],"target":first["trend_target"].numpy()[0],
                            "mask":first["trend_valid_mask"].numpy()[0]})
        assert action_alignment_error<1e-5
        assert reconstruction_error<2e-5
        assert total_anchors==goal_independent_samples
        comparisons=[]
        for i,a in enumerate(initial):
            for b in initial[i+1:]:
                q_error=float(np.max(np.abs(a["q"]-b["q"])))
                if q_error>1e-6:continue
                valid=a["mask"]&b["mask"]
                difference=(a["target"]-b["target"])**2
                early=valid & (np.arange(128)<16)
                late=valid & (np.arange(128)>=16)
                if not early.any() or not late.any():continue
                comparisons.append({"episode_a":a["id"],"episode_b":b["id"],"initial_q_max_difference":q_error,
                    "first_16_rms_difference":float(np.sqrt(difference[early].mean())),
                    "future_16_to_128_rms_difference":float(np.sqrt(difference[late].mean()))})
        chosen=max(comparisons,key=lambda r:r["future_16_to_128_rms_difference"]) if comparisons else None
        audit={"training_episodes":len(dataset.episodes),"valid_action_anchors":total_anchors,
            "updates_per_epoch":dataset.num_batches(64,16,8),"valid_trend_steps":valid_steps,
            "action_equals_next_state_max_error":action_alignment_error,
            "delta_cumsum_reconstruction_max_error":reconstruction_error,
            "anchors_crossing_description_change_within_128":phase_crossings,
            "phase_crossing_fraction":phase_crossings/total_anchors,
            "anchors_crossing_change_after_repeated_events":repeat_crossings,
            "same_initial_q_pairs":len(comparisons),"example_pair":chosen,
            "normalization":targets.statistics,
            "event_descriptions_usage":"audit only; not used by trend labels, model inputs, loss or sampling",
            "paired_motion_scope":"same initial robot state, different demonstrations; visual goal difference requires inspecting the corresponding images"}
        (root/"analysis/DATA_AUDIT.json").write_text(json.dumps(audit,indent=2)+"\n")
        if chosen:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from PIL import Image,ImageDraw
            a=next(v for v in initial if v["id"]==chosen["episode_a"])
            b=next(v for v in initial if v["id"]==chosen["episode_b"])
            dimensions=np.argsort(((a["target"]-b["target"])**2).mean(0))[-3:]
            fig,axes=plt.subplots(3,1,figsize=(8,6),sharex=True)
            for ax,j in zip(axes,dimensions):
                ax.plot(a["target"][:,j],label=f"episode {a['id']}")
                ax.plot(b["target"][:,j],label=f"episode {b['id']}")
                ax.axvline(16,color="black",linestyle="--",alpha=.5)
                ax.set_ylabel(f"delta q{j} / std");ax.grid(alpha=.2)
            axes[0].legend();axes[-1].set_xlabel("Future data step")
            fig.suptitle(f"{task}: same initial q, expert motion differences")
            fig.tight_layout()
            fig.savefig(root/"analysis/expert_future_motion_pair.png",dpi=150)
            plt.close(fig)
            canvas=Image.new("RGB",(640,270),"white");draw=ImageDraw.Draw(canvas)
            for col,item in enumerate([a,b]):
                raw=dataset._load(item["id"],"rgb")[0]
                image=Image.fromarray(np.asarray(raw).transpose(1,2,0)).resize((240,240))
                canvas.paste(image,(col*320+40,30))
                draw.text((col*320+40,8),f"expert episode {item['id']}: first head image",fill="black")
            canvas.save(root/"analysis/paired_initial_views.jpg",quality=90)
        audits[task]=audit
    (EXP/"queue.json").write_text(json.dumps({"jobs":queued,"fully_prepared":True,"preparation_finished":True},indent=2)+"\n")
    (EXP/"DATA_AUDIT.json").write_text(json.dumps(audits,indent=2)+"\n")
    for task,audit in audits.items():
        print(task,json.dumps({k:v for k,v in audit.items() if k not in ["normalization","event_descriptions_usage","paired_motion_scope"]}),flush=True)
    with (EXP/"findings.md").open("a") as handle:
        for task,audit in audits.items():
            handle.write("\n"+task+" 固定128步窗口审查："+json.dumps(audit,ensure_ascii=False)+"\n")

if __name__=="__main__":
    main()
