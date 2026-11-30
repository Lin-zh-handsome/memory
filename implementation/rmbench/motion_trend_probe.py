"""Offline EMA trend curves on expert demonstrations, never in action inference."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from data import EpisodeDataset
from models import HISTORY_DIM, build_policy
from motion_trend_targets import MotionTrendTargets
from train import configure_precision, cuda_observations

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment",type=Path,required=True)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--epoch",type=int,required=True)
    args=parser.parse_args()
    torch.set_num_threads(3);configure_precision()
    payload=torch.load(args.experiment/f"checkpoints/M7/epoch_{args.epoch:03d}.pt",
                       map_location="cpu",weights_only=False)
    cfg=payload["config"]
    policy=build_policy("M7",payload["shape_meta"],cfg)
    policy.load_state_dict(payload["ema"]);del payload
    policy.cuda().eval().requires_grad_(False)
    dataset=EpisodeDataset(args.data)
    targets=MotionTrendTargets(dataset,cfg["trend_aux"]["horizon"])
    chosen={}
    for ep in dataset.episodes[:2]:
        n=dataset._anchor_count(ep["steps"],cfg["horizon"],cfg["n_action_steps"])
        for t in [0,n//2]:chosen[(ep["id"],t)]=None
    error_sum=np.zeros((128,14),dtype=np.float64)
    valid_count=np.zeros(128,dtype=np.int64)
    carry=None;anchors=0
    for cpu in dataset.batches(cfg["batch_size"],cfg["horizon"],cfg["n_action_steps"],1,cfg["seed"]):
        if cpu["segment_start"]==0:carry=None
        condition,_,carry=policy.segment_condition(cuda_observations(cpu["obs"]),carry)
        latent=condition[cpu["anchors"].cuda(),-HISTORY_DIM:]
        hidden=policy.goal_head[1](policy.goal_head[0](latent))
        prediction=policy.trend_head(hidden).reshape(-1,128,14).cpu().numpy()
        start=cpu["segment_start"];stop=start+len(cpu["action"])
        truth=targets.batch(cpu["episode_id"],start,stop)
        target=truth["trend_target"].numpy();valid=truth["trend_valid_mask"].numpy()
        difference=(prediction-target)**2
        error_sum+=(difference*valid[...,None]).sum(0,dtype=np.float64)
        valid_count+=valid.sum(0)
        anchors+=len(prediction)
        for offset,t in enumerate(range(start,stop)):
            key=(cpu["episode_id"],t)
            if key in chosen:
                chosen[key]={"prediction":prediction[offset].copy(),
                             "target":target[offset].copy(),"valid":valid[offset].copy()}
        carry=None if cpu["end_of_episode"] else carry.detach()
    output=args.experiment/"analysis"/f"trend_epoch_{args.epoch:03d}"
    output.mkdir(parents=True,exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    examples=[]
    for (episode,t),data in chosen.items():
        if data is None:continue
        name=f"episode_{episode}_frame_{t}"
        np.savez_compressed(output/(name+".npz"),**data,scale=targets.scale)
        fig,axes=plt.subplots(7,2,figsize=(12,13),sharex=True)
        valid=data["valid"]
        for j,ax in enumerate(axes.flat):
            ax.plot(np.where(valid,data["target"][:,j],np.nan),label="expert",linewidth=1.2)
            ax.plot(np.where(valid,data["prediction"][:,j],np.nan),label="M7",linewidth=1.0)
            ax.set_ylabel(f"delta q{j}/std");ax.grid(alpha=.2)
            if not valid.all():ax.axvspan(int(valid.sum()),128,color="gray",alpha=.15)
        axes[0,0].legend()
        axes[-1,0].set_xlabel("Future data step");axes[-1,1].set_xlabel("Future data step")
        fig.suptitle(f"{cfg['task']} | EMA epoch {args.epoch} | expert {episode}, frame {t}")
        fig.tight_layout();fig.savefig(output/(name+".png"),dpi=130);plt.close(fig)
        examples.append({"episode_id":episode,"frame":t,"valid_steps":int(valid.sum()),
                         "figure":str((output/(name+".png")).relative_to(args.experiment))})
    mse=error_sum/np.maximum(valid_count[:,None],1)
    summary={"complete":True,"epoch":args.epoch,"weights":"EMA",
      "scope":"offline diagnostic on the 50 training demonstrations; not a held-out success metric",
      "anchors":anchors,"valid_trend_steps":int(valid_count.sum()),
      "normalized_masked_mse":float(error_sum.sum()/(valid_count.sum()*14)),
      "mse_by_future_step":mse.mean(1).tolist(),"mse_by_dimension":
          (error_sum.sum(0)/valid_count.sum()).tolist(),
      "valid_anchors_by_future_step":valid_count.tolist(),"examples":examples,
      "formal_inference_trend_head_calls":0}
    path=args.experiment/f"analysis/trend_epoch_{args.epoch:03d}.json"
    temporary=path.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary,indent=2)+"\n");temporary.replace(path)
    print(json.dumps(summary),flush=True)

if __name__=="__main__":
    main()
