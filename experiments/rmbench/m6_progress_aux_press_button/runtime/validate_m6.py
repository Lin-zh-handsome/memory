"""Focused correctness checks for the single-variable M5/M6 experiment."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch.nn import functional as F
from data import EpisodeDataset, observation_meta
from goal_targets import GoalTargets
from models import HISTORY_DIM, build_policy
from progress_targets import ProgressTargets
from train import configure_precision, move_batch

BASE = Path("/home/linzhenghong/project/rmbench_m0_m3")
EXP = BASE / "experiments/rmbench/m6_progress_aux_press_button"
ROOT = EXP / "press_button/seed0"
torch.set_num_threads(3)
configure_precision()
cfg = json.loads((ROOT/"configs/protocol.json").read_text())
dataset = EpisodeDataset(BASE/"experiments/rmbench/m5_ablation_seeds/datasets/press_button/prepared")
target_dir = BASE/"experiments/rmbench/m5_ablation_seeds/press_button/annotations"
progress = ProgressTargets(target_dir, dataset.episodes, cfg["horizon"], cfg["n_action_steps"])
dataset.goal_targets = GoalTargets(target_dir, dataset.episodes, cfg["goal_aux"]["target_shape"])
assert progress.num_classes == 11
assert progress.statistics["valid_action_anchors"] == dataset.num_samples(16,8) == 25952
for episode in dataset.episodes:
    ep = episode["id"]
    for index, end in enumerate(progress.end_frames[ep]):
        if end < episode["steps"]:
            assert progress.labels[ep][end-1] == index
            assert progress.labels[ep][end] == index+1
assert progress.labels[0][64] == 0 and progress.labels[0][75] == 0 and progress.labels[0][76] == 1
spec = importlib.util.spec_from_file_location("original_m5_models",
       BASE/"source/m5-goal-spatial-r3m/implementation/rmbench/models.py")
original = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = original
spec.loader.exec_module(original)
meta = observation_meta(cfg)
torch.manual_seed(0)
m5 = original.build_policy("M5",meta,cfg)
rng5 = torch.get_rng_state().clone()
torch.manual_seed(0)
m6 = build_policy("M6",meta,cfg)
assert torch.equal(rng5,torch.get_rng_state())
common5 = dict(m5.named_parameters())
common6 = dict(m6.named_parameters())
assert set(common6)-set(common5) == {"progress_head.0.weight","progress_head.0.bias",
                                   "progress_head.2.weight","progress_head.2.bias"}
assert all(torch.equal(value,common6[name]) for name,value in common5.items())
shared_tensors = len(common5)
normalizer = dataset.normalizer(cfg["vision"])
m5.set_normalizer(normalizer)
m6.set_normalizer(normalizer)
m5.cuda().train()
m6.cuda().train()
cpu_batch = next(dataset.batches(64,16,8,1,0))
start = cpu_batch["segment_start"]
cpu_batch["progress_label"] = progress.batch(cpu_batch["episode_id"],start,start+len(cpu_batch["action"]))
batch5 = move_batch(cpu_batch,"M5",0.02)
batch6 = move_batch(cpu_batch,"M6",0.02,0.02)
with torch.no_grad():
    torch.manual_seed(123)
    m5.compute_loss(batch5)
    parts5 = [float(x) for x in m5.loss_parts]
    torch.manual_seed(123)
    m6.compute_loss(batch6)
    parts6 = [float(x) for x in m6.loss_parts]
assert parts5 == parts6[:2], (parts5,parts6)
m6.zero_grad(set_to_none=True)
torch.manual_seed(124)
condition, _, carry = m6.segment_condition(batch6["obs"])
latent = condition[batch6["anchors"],-HISTORY_DIM:]
loss_progress = F.cross_entropy(m6.progress_head(latent),batch6["progress_label"])
loss_progress.backward()
gradients = {
    name: float(dict(m6.named_parameters())[name].grad.abs().sum())
    for name in ["goal_latent.0.weight","history_mamba.in_proj.weight"]
}
assert all(value > 0 for value in gradients.values())
assert carry.detach().ssm.grad_fn is None and carry.detach().conv.grad_fn is None
m6.zero_grad(set_to_none=True)
del condition, latent, carry
# Exercise the real deployment loader without writing a fake formal checkpoint.
sys.path.insert(0,str(BASE/"source/m6-progress-aux/implementation"))
import rmbench.evaluate as evaluate
payload = {"model_variant":"M6","epoch":50,"config":cfg,"shape_meta":meta,"ema":m6.state_dict()}
args = SimpleNamespace(command="rollout",model="M6",epoch=50,experiment=ROOT)
with patch.object(evaluate.torch,"load",return_value=payload):
    deployed = evaluate.get_policy(args,cfg)
assert not hasattr(deployed,"progress_head")
assert {n:tuple(p.shape) for n,p in deployed.named_parameters()} == {
    n:tuple(p.shape) for n,p in m5.named_parameters()}
counts = evaluate.parameter_counts(deployed,"M6")
assert counts["inference_parameters"] == 305355470, counts
assert counts["training_parameters"] == 306639833, counts
def unexpected_aux(*_):
    raise AssertionError("An auxiliary head was called during action inference")
deployed.goal_head.register_forward_hook(unexpected_aux)
m5.goal_head.register_forward_hook(unexpected_aux)
m5.eval()
for policy in [m5,deployed]:
    policy.reset_memory([0])
    for t in range(2):
        policy.update_observation({k:v[t:t+1] for k,v in batch5["obs"].items()},[0])
with torch.no_grad():
    a5=m5.predict_stream([0],generator=torch.Generator(device="cuda").manual_seed(0))["action"]
    a6=deployed.predict_stream([0],generator=torch.Generator(device="cuda").manual_seed(0))["action"]
assert all(torch.equal(value,deployed.state_dict()[name]) for name,value in m5.state_dict().items())
torch.testing.assert_close(a5,a6,rtol=1e-5,atol=1e-5)
result = {
    "passed":True, "shared_parameter_tensors_identical":shared_tensors,
    "shared_initialization_rng_identical":True,
    "initial_ddpm_and_goal_losses_identical":{"M5":parts5,"M6":parts6[:2]},
    "progress_gradient_into_shared_features":gradients,
    "tbptt_detach_retained":True,"deployment_progress_head_present":False,
    "deployment_module_tree_matches_original_M5":True,
    "same_initialized_action_prediction_within_float32_tolerance":True,
    "max_action_difference":float((a5-a6).abs().max()),
    **counts, "progress_label_statistics":progress.statistics,
}
(EXP/"VALIDATION.json").write_text(json.dumps(result,indent=2)+chr(10))
print(json.dumps(result),flush=True)
