"""Requested pretraining, common-initialization and real-loss gradient checks on CPU."""
import copy,gc,json,random,sys,time
from pathlib import Path
import numpy as np
import torch
from torch import nn
CODE=Path(__file__).resolve().parent
sys.path[:0]=[str(CODE.parent),str(CODE.parents[1]),str(CODE)]
from m5_r3m import models as candidate
from rmbench import models as baseline
from data import EpisodeDataset, observation_meta
from goal_targets import GoalTargets
from spatial_goal_targets import R3MSpatial

BASE=Path("/home/linzhenghong/project/rmbench_m0_m3")
EXP=BASE/"experiments/rmbench/m5_r3m_press_button"

def seed():
    random.seed(0);np.random.seed(0);torch.manual_seed(0)

def main():
    torch.set_num_threads(3)
    refs=json.loads((EXP/"references.json").read_text())
    cfg=json.loads((EXP/"configs/protocol.json").read_text())
    old=json.loads((Path(refs["reference_seed0"])/"configs/protocol.json").read_text())
    # Thresholds are not used for initialization checks or the first protected event.
    cfg["event_thresholds"]=old["event_thresholds"]
    dataset=EpisodeDataset(Path(refs["data"]))
    assert len(dataset.episodes)==50
    seed();reference=baseline.build_policy("M5",observation_meta(old),old)
    baseline_rng=torch.get_rng_state().clone()
    seed();policy=candidate.build_policy("M5",observation_meta(cfg),cfg)
    candidate_rng=torch.get_rng_state().clone()
    assert torch.equal(baseline_rng,candidate_rng), "Pretraining changed subsequent random sequence"
    old_params=dict(reference.named_parameters());new_params=dict(policy.named_parameters())
    assert old_params.keys()==new_params.keys()
    nonvisual=[n for n in old_params if not n.startswith("obs_encoder.")]
    assert all(torch.equal(old_params[n],new_params[n]) for n in nonvisual)
    assert [(n,type(m).__name__) for n,m in reference.named_modules()]==[(n,type(m).__name__) for n,m in policy.named_modules()]
    total=sum(p.numel() for n,p in new_params.items() if not n.startswith("normalizer."))
    inference=sum(p.numel() for n,p in new_params.items() if not n.startswith(("normalizer.","goal_head.")))
    assert total==sum(p.numel() for n,p in old_params.items() if not n.startswith("normalizer."))
    assert inference==305355470
    raw=torch.load(cfg["vision"]["pretrained_checkpoint"],map_location="cpu",weights_only=True)
    raw=raw.get("r3m",raw)
    source={k.split("convnet.",1)[1]:v for k,v in raw.items() if k.startswith(("convnet.","module.convnet."))}
    backbone=policy.obs_encoder.key_model_map["head_camera"]
    convolutions=[n+".weight" for n,m in backbone.named_modules() if isinstance(m,nn.Conv2d)]
    assert len(convolutions)==20
    assert all(torch.equal(backbone.state_dict()[n],source[n]) for n in convolutions)
    assert all(torch.equal(m.weight,torch.ones_like(m.weight)) and torch.equal(m.bias,torch.zeros_like(m.bias))
               for m in backbone.modules() if isinstance(m,nn.GroupNorm))
    assert not any(isinstance(m,nn.BatchNorm2d) for m in backbone.modules())
    assert all(p.requires_grad for p in policy.obs_encoder.parameters())
    result={
        "model":"M5-R3M","preflight_device":"cpu","convolution_tensors_loaded":len(convolutions),
        "pretrained_loading":policy.obs_encoder.pretrained_info,
        "nonvisual_parameter_tensors_identical":len(nonvisual),
        "post_initialization_rng_identical":True,"module_tree_identical":True,
        "trainable_parameters":total,"inference_parameters":inference,
        "teacher_targets_reused":refs["targets"],"training_demonstrations":len(dataset.episodes),
        "optimizer_groups":1,"formal_learning_rate":cfg["optimizer"]["lr"],
    }
    del reference,old_params;gc.collect()
    teacher=R3MSpatial(refs["teacher_checkpoint"])
    teacher_state={n:v.clone() for n,v in teacher.state_dict().items()}
    assert not any(p.requires_grad for p in teacher.parameters())
    assert set(map(id,policy.parameters())).isdisjoint(set(map(id,teacher.parameters())))
    dataset.goal_targets=GoalTargets(Path(refs["targets"]),dataset.episodes,cfg["goal_aux"]["target_shape"])
    raw_batch=next(dataset.batches(cfg["batch_size"],cfg["horizon"],cfg["n_action_steps"],1,0))
    # Two real action anchors are sufficient for the requested end-to-end update check.
    count=2
    obs={k:v[:count].float().div(255) if v.dtype==torch.uint8 else v[:count].float()
         for k,v in raw_batch["obs"].items()}
    batch={"obs":obs,"action":raw_batch["action"][:count],
           "anchors":raw_batch["anchors"][:count],"goal_feature":raw_batch["goal_feature"][:count],
           "goal_valid_mask":raw_batch["goal_valid_mask"][:count],"goal_weight":0.02}
    assert batch["goal_valid_mask"].any()
    policy.set_normalizer(dataset.normalizer(cfg["vision"]))
    policy.train()
    before=backbone.conv1.weight.detach().clone()
    # CPU diagnostic uses the CPU implementation; formal training retains original fused AdamW.
    opts={k:v for k,v in cfg["optimizer"].items() if k not in ("name","fused")}
    optimizer=torch.optim.AdamW(policy.parameters(),**opts)
    loss,carry=policy.compute_loss(batch)
    assert torch.isfinite(loss)
    loss.backward()
    grad=backbone.conv1.weight.grad
    assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum()>0
    result["visual_conv1_gradient_norm"]=grad.norm().item()
    optimizer.step()
    difference=(backbone.conv1.weight.detach()-before).abs()
    assert difference.max()>0
    result["visual_conv1_max_update"]=difference.max().item()
    assert all(torch.equal(v,teacher.state_dict()[n]) for n,v in teacher_state.items())
    result["teacher_unchanged_after_student_update"]=True
    result["teacher_student_parameters_independent"]=True
    result["real_batch_loss"]=loss.item()
    result["ddpm_loss"],result["goal_loss"]=map(float,policy.loss_parts)
    policy.eval()
    with torch.no_grad():
        visual=backbone(torch.zeros(1,3,84,84))
    assert visual.shape==(1,512)
    result["visual_output_shape"]=list(visual.shape)
    result["pass"]=True
    (EXP/"preflight.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)

if __name__=="__main__":
    main()
