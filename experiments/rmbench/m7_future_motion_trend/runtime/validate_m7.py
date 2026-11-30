"""Targeted real-data checks for M7 alignment, gradients and unchanged deployment."""
import gc
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from data import EpisodeDataset, observation_meta
from goal_targets import GoalTargets
from models import HISTORY_DIM, build_policy
from motion_trend_targets import MotionTrendTargets
from train import configure_precision, move_batch

BASE=Path("/home/linzhenghong/project/rmbench_m0_m3")
EXP=BASE/"experiments/rmbench/m7_future_motion_trend"
CODE=BASE/"source/m7-future-motion/implementation/rmbench"
torch.set_num_threads(3)
configure_precision()
spec=importlib.util.spec_from_file_location("reference_m5_models",
     BASE/"source/m5-goal-spatial-r3m/implementation/rmbench/models.py")
original=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=original
spec.loader.exec_module(original)
results={}
for job in json.loads((EXP/"queue.json").read_text())["jobs"]:
    root=Path(job["root"]);task=root.parent.name
    cfg=json.loads((root/"configs/protocol.json").read_text())
    dataset=EpisodeDataset(job["data"])
    dataset.goal_targets=GoalTargets(Path(job["targets"]),dataset.episodes,cfg["goal_aux"]["target_shape"])
    targets=MotionTrendTargets(dataset,128)
    meta=observation_meta(cfg)
    torch.manual_seed(0);m5=original.build_policy("M5",meta,cfg)
    common_rng=torch.get_rng_state().clone()
    torch.manual_seed(0);m7=build_policy("M7",meta,cfg)
    assert torch.equal(common_rng,torch.get_rng_state())
    p5,p7=dict(m5.named_parameters()),dict(m7.named_parameters())
    assert set(p7)-set(p5)=={"trend_head.weight","trend_head.bias"}
    assert all(torch.equal(value,p7[name]) for name,value in p5.items())
    shared_tensors=len(p5)
    normalizer=dataset.normalizer(cfg["vision"])
    m5.set_normalizer(normalizer);m7.set_normalizer(normalizer)
    m5.cuda().train();m7.cuda().train()
    cpu=next(dataset.batches(64,16,8,1,0))
    trend_start=cpu["segment_start"]
    cpu.update(targets.batch(cpu["episode_id"],trend_start,trend_start+len(cpu["action"])))
    b5=move_batch(cpu,"M5",0.02)
    b7=move_batch(cpu,"M7",0.02,0.02)
    with torch.no_grad():
        torch.manual_seed(123);m5.compute_loss(b5)
        base_parts=[float(x) for x in m5.loss_parts]
        torch.manual_seed(123);m7.compute_loss(b7)
        extra_parts=[float(x) for x in m7.loss_parts]
    np.testing.assert_allclose(base_parts,extra_parts[:2],rtol=1e-6,atol=1e-6)
    # Labels differ, but the U-Net receives identical current/past conditioning.
    captured=[]
    hook=m7.model.register_forward_pre_hook(
        lambda module,args,kwargs:captured.append(kwargs["global_cond"].detach().clone()),with_kwargs=True)
    alternative={**b7,"trend_target":b7["trend_target"]+0.5*b7["trend_valid_mask"].unsqueeze(-1)}
    with torch.no_grad():
        torch.manual_seed(125);m7.compute_loss(b7);parts_a=[float(x) for x in m7.loss_parts]
        torch.manual_seed(125);m7.compute_loss(alternative);parts_b=[float(x) for x in m7.loss_parts]
    hook.remove()
    assert torch.equal(captured[0],captured[1])
    np.testing.assert_allclose(parts_a[:2],parts_b[:2],rtol=0,atol=0)
    assert abs(parts_a[2]-parts_b[2])>1e-6
    # Actual terminal data windows: padding values and gradients must be ignored.
    ep=dataset.episodes[0]
    count=dataset._anchor_count(ep["steps"],16,8)
    tail=targets.batch(ep["id"],count-2,count)
    target=tail["trend_target"].cuda()
    mask=tail["trend_valid_mask"].cuda()
    prediction=torch.zeros_like(target,requires_grad=True)
    mask_loss=m7.motion_trend_loss(prediction,target,mask)
    changed=target.clone();changed[~mask]=1e6
    assert float(mask_loss)==float(m7.motion_trend_loss(prediction,changed,mask))
    mask_loss.backward()
    assert torch.count_nonzero(prediction.grad[~mask])==0
    # Isolate trend gradients into the shared auxiliary hidden state and memory.
    m7.zero_grad(set_to_none=True)
    condition,_,carry=m7.segment_condition(b7["obs"])
    latent=condition[b7["anchors"],-HISTORY_DIM:]
    hidden=m7.goal_head[1](m7.goal_head[0](latent))
    predicted=m7.trend_head(hidden).reshape(-1,128,14)
    trend_loss=m7.motion_trend_loss(predicted,b7["trend_target"],b7["trend_valid_mask"])
    trend_loss.backward()
    grads={name:float(dict(m7.named_parameters())[name].grad.abs().sum())
           for name in ["goal_head.0.weight","goal_latent.0.weight","history_mamba.in_proj.weight"]}
    assert all(value>0 for value in grads.values())
    assert m7.goal_head[2].weight.grad is None
    assert all(value.grad is None for value in m7.model.parameters())
    assert carry.detach().ssm.grad_fn is None and carry.detach().conv.grad_fn is None
    m7.zero_grad(set_to_none=True)
    del condition,latent,hidden,predicted,carry,captured
    sys.path.insert(0,str(CODE.parent))
    import rmbench.evaluate as evaluate
    payload={"model_variant":"M7","epoch":50,"config":cfg,"shape_meta":meta,"ema":m7.state_dict()}
    args=SimpleNamespace(command="rollout",model="M7",epoch=50,experiment=root)
    with patch.object(evaluate.torch,"load",return_value=payload):
        deployed=evaluate.get_policy(args,cfg)
    assert not hasattr(deployed,"trend_head")
    assert {n:tuple(p.shape) for n,p in deployed.named_parameters()}=={n:tuple(p.shape) for n,p in m5.named_parameters()}
    counts=evaluate.parameter_counts(deployed,"M7")
    assert counts=={"training_parameters":307066062,"inference_parameters":305355470},counts
    assert all(torch.equal(value,deployed.state_dict()[name]) for name,value in m5.state_dict().items())
    def forbidden_aux(*_):raise AssertionError("Auxiliary head executed during formal action inference")
    deployed.goal_head.register_forward_hook(forbidden_aux)
    m5.goal_head.register_forward_hook(forbidden_aux)
    m5.eval()
    for policy in [m5,deployed]:
        policy.reset_memory([0])
        for t in range(2):
            policy.update_observation({k:v[t:t+1] for k,v in b5["obs"].items()},[0])
    with torch.no_grad():
        a5=m5.predict_stream([0],generator=torch.Generator(device="cuda").manual_seed(0))["action"]
        a7=deployed.predict_stream([0],generator=torch.Generator(device="cuda").manual_seed(0))["action"]
    torch.testing.assert_close(a5,a7,rtol=1e-5,atol=1e-5)
    results[task]={"passed":True,"shared_parameter_tensors_identical":shared_tensors,
        "shared_initialization_rng_identical":True,"initial_M5_losses":base_parts,
        "initial_M7_losses":extra_parts,"future_targets_do_not_change_policy_conditioning":True,
        "terminal_padding_ignored_in_loss_and_gradient":True,"shared_trend_gradients":grads,
        "trend_only_loss_has_no_unet_or_visual_output_gradients":True,
        "tbptt_detach_preserved":True,"deployment_module_tree_matches_original_M5":True,
        "deployment_has_trend_head":False,"formal_auxiliary_head_calls":0,
        "max_initialized_action_difference":float((a5-a7).abs().max()),**counts}
    print(task,json.dumps(results[task]),flush=True)
    del m5,m7,deployed,payload,p5,p7,b5,b7,cpu,prediction,target,changed,alternative,grads
    gc.collect();torch.cuda.empty_cache()
(EXP/"VALIDATION.json").write_text(json.dumps(results,indent=2)+chr(10))
