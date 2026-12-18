"""Six pre-training checks on the full-width network, using CPU and the M5 protocol."""
import argparse
import copy
import json
from pathlib import Path
import tempfile

import torch
from diffusers import DDIMScheduler

from rmbench.data import EpisodeDataset, observation_meta
from rmbench.models import build_policy, DGFILM_VARIANT, OrderedEvents
from .unet_dgfilm import DecoupledGatedResBlock1D


def counts(policy):
    sizes = {k: p.numel() for k, p in policy.named_parameters() if p.requires_grad}
    return sum(v for k, v in sizes.items() if not k.startswith("goal_head.")), sum(sizes.values())


def batch(n=8):
    return {
        "obs": {"head_camera": torch.rand(n, 3, 96, 96), "agent_pos": torch.rand(n, 14)},
        "action": torch.rand(n, 16, 14), "goal_feature": torch.randn(n, 9, 512),
        "goal_valid_mask": torch.arange(n) % 2 == 0, "goal_weight": 0.02,
    }


def gradient_ok(name, module):
    # ModuleAttrMixin carries a zero-element device marker without a gradient.
    grads = [p.grad for p in module.parameters() if p.requires_grad and p.numel()]
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads), name
    assert any(torch.count_nonzero(g) for g in grads), name


def detached(carry):
    state = [carry.conv, carry.ssm, carry.previous_feature, carry.history, carry.condition]
    assert type(carry.events) is OrderedEvents and carry.events.records
    for event in carry.events.records:
        state.extend((event.visual, event.history))
    assert all(t.grad_fn is None and not t.requires_grad for t in state)


def main(root, data):
    torch.set_num_threads(6)
    torch.manual_seed(0)
    cfg = json.loads((root / "seed0/configs/protocol.json").read_text())
    meta = observation_meta(cfg)
    old = build_policy("M5", meta, cfg)
    baseline = counts(old)
    assert baseline == (305355470, 306605518), baseline
    del old
    torch.manual_seed(0)
    policy = build_policy(DGFILM_VARIANT, meta, cfg)
    policy.set_normalizer(EpisodeDataset(data).normalizer(cfg["vision"]))
    inference, trainable = counts(policy)
    print("1 counts M5", baseline, "DGFiLM", (inference, trainable), "delta", inference - baseline[0])
    assert 304500000 <= inference <= 304700000 and trainable - inference == 1250048
    model = policy.model
    blocks = [b for b in model.modules() if isinstance(b, DecoupledGatedResBlock1D)]
    assert all(sum(b.stage == s for b in blocks) == 4 for s in ("shallow", "mid", "deep"))
    assert all(b.use_mem_gate == b.use_memory == (b.stage != "shallow") for b in blocks)
    policy.train()
    loss, carry = policy.compute_loss(batch())
    assert torch.isfinite(loss)
    loss.backward()
    for name in ("obs_encoder", "history_mamba", "event_attention", "goal_latent", "goal_head",
                 "model.visual_norm", "model.loc_summary"):
        gradient_ok(name, policy.get_submodule(name))
    for i, b in enumerate(blocks):
        if b.use_memory:
            gradient_ok(f"memory {i}", b.mem_cond_encoder)
            gradient_ok(f"gate {i}", b.mem_gate)
    print("2 backward loss", loss.item(), "finite gradients in all named modules and 8 memory/gate pairs")
    del loss
    carry = carry.detach()
    policy.zero_grad(set_to_none=True)
    ema = copy.deepcopy(policy)
    assert ema.model.visual_norm.weight.data_ptr() != model.visual_norm.weight.data_ptr()
    del ema
    print("3 deepcopy passed")
    with torch.no_grad():
        # A fixed denoising input isolates dropout from random crops and diffusion noise.
        x, t, cond = torch.randn(32, 16, 14), torch.arange(32), torch.randn(32, 1564)
        loc, deep, mem = model.split_condition(cond)
        assert torch.equal(mem, cond[:, 1052:])
        dropped = (deep[:, :512] == 0).all(-1)
        assert dropped.any() and not dropped.all()
        for start in (0, 526):
            assert torch.equal(deep[:, start+512:start+526], cond[:, start+512:start+526])
            assert (deep[dropped, start:start+512] == 0).all()
        assert torch.equal(loc[~dropped], deep[~dropped])
        delta = (model(x, t, global_cond=cond) - model(x, t, global_cond=cond)).abs().max().item()
        assert 0 < delta < float("inf")
        policy.eval()
        loc, deep, _ = model.split_condition(cond)
        assert deep is loc
        ids = [0, 1]
        policy.reset_memory(ids)
        calls = []
        hook = policy.event_attention.register_forward_hook(lambda *args: calls.append(1))
        for _ in range(2):
            policy.update_observation(batch(2)["obs"], ids)
        assert len(calls) == 2 * len(ids)

        def predict(steps):
            policy.num_inference_steps = steps
            out = policy.predict_stream(ids, generator=torch.Generator().manual_seed(100000))["action"]
            assert out.shape == (2, 8, 14) and torch.isfinite(out).all()
            assert len(calls) == 2 * len(ids), "unexpected memory retrieval during sampling"
            return out

        a, b = predict(100), predict(100)
        assert torch.equal(a, b)
        print("4 train max delta", delta, "eval DDPM100 max delta", (a - b).abs().max().item())
        predict(20)
        ddpm = policy.noise_scheduler
        policy.noise_scheduler = DDIMScheduler.from_config(ddpm.config)
        predict(20)
        policy.noise_scheduler = ddpm
        policy.num_inference_steps = cfg["num_inference_steps"]
        hook.remove()
        policy.reset_memory(ids)
        print("5 DDPM100, DDPM20, DDIM20 finite [2, 8, 14], no retrieval in denoising")
    policy.train()
    detached(carry)
    loss2, carry = policy.compute_loss(batch(), carry)
    assert torch.isfinite(loss2) and carry.time == 16
    loss2.backward()
    detached(carry.detach())
    policy.zero_grad(set_to_none=True)
    with tempfile.TemporaryFile(dir=root) as buf:
        torch.save(policy.state_dict(), buf)
        buf.seek(0)
        restored = build_policy(DGFILM_VARIANT, meta, cfg)
        restored.load_state_dict(torch.load(buf, weights_only=True, map_location="cpu"), strict=True)
    print("6 two detached segments, second backward and strict reload passed")
    print("PASS 6/6")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    main(args.root, args.data)
