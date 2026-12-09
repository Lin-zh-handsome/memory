"""Train the matched Stanford CNN-DP and continuous-memory RMBench policies."""
import argparse
import copy
import csv
import json
import os
from pathlib import Path
import random
import signal
import time

from diffusers.optimization import get_scheduler
from diffusion_policy.model.diffusion.ema_model import EMAModel
import numpy as np
import torch

from data import EpisodeDataset, observation_meta
from models import EVENT_VARIANTS, PAST_ACTION_VARIANTS, POLICY_VARIANTS, build_policy
from memory_calibration import calibrate_policy, apply_checkpoint_memory, validate_fresh_protocol, append_calibration_log


def atomic_save(payload, path):
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def configure_precision():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


def cuda_observations(observations):
    return {
        key: (value.to("cuda", dtype=torch.float32).div_(255)
              if value.dtype == torch.uint8 else value.to("cuda"))
        for key, value in observations.items()
    }


def move_batch(batch, variant, goal_weight=None):
    obs = cuda_observations(batch["obs"])
    action = batch["action"].to("cuda")
    if variant == "M0":
        previous = cuda_observations(batch["previous_obs"])
        n = len(action)
        obs = {
            key: torch.stack((torch.cat((previous[key], value[:n - 1])), value[:n]), dim=1)
            for key, value in obs.items()
        }
        return {"obs": obs, "action": action}
    result = {"obs": obs, "action": action, "anchors": batch["anchors"].to("cuda")}
    if variant == "M5":
        result.update(goal_feature=batch["goal_feature"].to("cuda"),
                      goal_valid_mask=batch["goal_valid_mask"].to("cuda"), goal_weight=goal_weight)
    elif variant in PAST_ACTION_VARIANTS:
        result.update(past_action=batch["past_action"].to("cuda"),
                      past_mask=batch["past_mask"].to("cuda"))
    return result


def effective_goal_weight(config, epoch):
    return config["weight"] * min((epoch - 1) / (config["warmup_epochs"] - 1), 1.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--model", required=True, choices=POLICY_VARIANTS)
    parser.add_argument("--goal-targets", type=Path)
    args = parser.parse_args()
    root, variant = args.root, args.model
    uses_memory = variant != "M0"
    uses_goal = variant == "M5"
    uses_past = variant in PAST_ACTION_VARIANTS
    if uses_goal != (args.goal_targets is not None):
        parser.error("--goal-targets is required only for M5")
    cfg = json.loads((root / "configs/protocol.json").read_text())
    validate_fresh_protocol(cfg, variant, resuming=(root / "checkpoints" / variant / "latest.pt").exists())
    dynamic_memory = variant in EVENT_VARIANTS and cfg.get("memory_calibration", {}).get("enabled", False)
    memory_calibration_state = None
    if variant in EVENT_VARIANTS and not dynamic_memory and "event_thresholds" not in cfg:
        raise RuntimeError("Set the event thresholds calibrated on training demonstrations first")
    seed = cfg["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.set_num_threads(3)
    configure_precision()

    dataset = EpisodeDataset(args.data)
    if uses_goal:
        from goal_targets import GoalTargets
        dataset.goal_targets = GoalTargets(args.goal_targets, dataset.episodes,
                                          cfg["goal_aux"].get("target_shape", (512,)))
    batch_size, horizon = cfg["batch_size"], cfg["horizon"]
    n_action_steps = cfg["n_action_steps"]
    steps_per_epoch = dataset.num_batches(batch_size, horizon, n_action_steps)
    samples_per_epoch = dataset.num_samples(horizon, n_action_steps)
    meta = observation_meta(cfg)
    policy = build_policy(variant, meta, cfg)
    policy.set_normalizer(dataset.normalizer(cfg["vision"]))
    policy.cuda()
    ema_policy = copy.deepcopy(policy)
    ema_policy.requires_grad_(False)
    ema_opts = {k: v for k, v in cfg["ema"].items() if k != "enabled"}
    ema = EMAModel(ema_policy, **ema_opts)
    optimizer_opts = {k: v for k, v in cfg["optimizer"].items() if k != "name"}
    optimizer = torch.optim.AdamW(policy.parameters(), **optimizer_opts)
    scheduler = get_scheduler(cfg["lr_scheduler"]["name"], optimizer,
                              num_warmup_steps=cfg["lr_scheduler"]["warmup_steps"],
                              num_training_steps=steps_per_epoch * cfg.get("lr_schedule_epochs", cfg["epochs"]))

    ckdir = root / "checkpoints" / variant
    ckdir.mkdir(parents=True, exist_ok=True)
    latest = ckdir / "latest.pt"
    header = {"model_variant": variant, "seed": seed, "config": cfg, "cfg": cfg,
              "shape_meta": meta}
    (root / "logs").mkdir(exist_ok=True)
    log_path = root / "logs" / f"{variant}_epochs.csv"
    trainable = {name: param.numel() for name, param in policy.named_parameters() if param.requires_grad}
    auxiliary_prefix = "goal_head." if uses_goal else "past_head."
    parameter_counts = {
        "trainable_parameters": sum(trainable.values()),
        "inference_parameters": sum(size for name, size in trainable.items()
                                    if not name.startswith(auxiliary_prefix)),
    }
    model_config = {**cfg, "model": variant, "shape_meta": meta, **parameter_counts,
                    "updates_per_epoch": steps_per_epoch, "samples_per_epoch": samples_per_epoch}
    (root / "configs" / f"{variant}.json").write_text(json.dumps(model_config, indent=2) + "\n")
    first_epoch, consumed_batches, global_step = 1, 0, 0
    totals = np.zeros(4 if uses_goal else 3)
    count = 0
    carry = None

    if latest.exists():
        saved = torch.load(latest, map_location="cpu", weights_only=False)
        if saved["config"] != cfg or saved["model_variant"] != variant:
            raise RuntimeError("Cannot resume with a different protocol or model")
        policy.load_state_dict(saved["model"])
        ema_policy.load_state_dict(saved["ema"])
        apply_checkpoint_memory(policy, saved)
        apply_checkpoint_memory(ema_policy, saved, "ema_event_thresholds")
        memory_calibration_state = saved.get("memory_calibration_state")
        policy.normalizer.cuda()
        ema_policy.normalizer.cuda()
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        global_step = saved["global_step"]
        ema.optimization_step = global_step
        first_epoch = saved["next_epoch"]
        consumed_batches = saved["consumed_batches"]
        totals = saved["totals"]
        count = saved["count"]
        if saved.get("carry") is not None:
            carry = saved["carry"].to("cuda")
        random.setstate(saved["python_rng"])
        np.random.set_state(saved["numpy_rng"])
        torch.set_rng_state(saved["torch_rng"])
        torch.cuda.set_rng_state(saved["cuda_rng"])
        print(json.dumps({"resume_epoch": first_epoch, "batch": consumed_batches,
                          "global_step": global_step}), flush=True)
        del saved

    stop = False
    def request_stop(*_):
        nonlocal stop
        stop = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    def save_resume(epoch, batch_index, epoch_totals, n_samples, carry=None):
        save_start = time.monotonic()
        atomic_save({
            **header, "next_epoch": epoch, "consumed_batches": batch_index,
            "global_step": global_step, "totals": epoch_totals, "count": n_samples,
            "carry": None if carry is None else carry.to("cpu"),
            "runtime_event_thresholds": getattr(policy, "event_thresholds", None),
            "ema_event_thresholds": getattr(ema_policy, "event_thresholds", None),
            "memory_calibration_state": memory_calibration_state,
            "model": policy.state_dict(), "ema": ema_policy.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(),
        }, latest)
        print(json.dumps({"resume_saved": True, "next_epoch": epoch, "batch": batch_index,
                          "global_step": global_step, "checkpoint_seconds": time.monotonic() - save_start}),
              flush=True)

    def refresh_memory(epoch):
        nonlocal memory_calibration_state
        if not dynamic_memory:
            return
        interval = cfg["memory_calibration"].get("refresh_every_epochs", 1)
        if interval < 1:
            raise ValueError("Memory calibration interval must be positive")
        if epoch and epoch % interval and epoch not in cfg["eval_epochs"]:
            return
        results = {}
        for role, model in (("training_policy", policy), ("ema", ema_policy)):
            result = calibrate_policy(model, dataset, cfg, model_variant=variant,
                                      epoch=epoch, weight_role=role)
            model.event_thresholds = result["event_thresholds"].copy()
            results[role] = result
        memory_calibration_state = results
        append_calibration_log(root / "logs/memory_calibration.jsonl", results)

    if dynamic_memory and memory_calibration_state is None:
        if carry is not None:
            raise RuntimeError("Cannot recalibrate an unidentified mid-episode resume")
        refresh_memory(first_epoch - 1)

    print(json.dumps({"model": variant, "seed": seed, "updates_per_epoch": steps_per_epoch,
                      "samples_per_epoch": samples_per_epoch,
                      **parameter_counts}), flush=True)
    for epoch in range(first_epoch, cfg["epochs"] + 1):
        start = time.monotonic()
        policy.train()
        weight = effective_goal_weight(cfg["goal_aux"], epoch) if uses_goal else None
        torch.cuda.reset_peak_memory_stats()
        for index, cpu_batch in enumerate(
            dataset.batches(batch_size, horizon, n_action_steps, epoch, seed), start=1
        ):
            if index <= consumed_batches:
                continue
            batch = move_batch(cpu_batch, variant, weight)
            optimizer.zero_grad(set_to_none=True)
            if uses_memory:
                if cpu_batch["segment_start"] == 0:
                    carry = None
                elif carry is None:
                    raise RuntimeError("Cannot continue an episode without its TBPTT state")
                loss, carry = policy.compute_loss(batch, carry)
            else:
                loss = policy.compute_loss(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{variant} non-finite loss at epoch {epoch} batch {index}")
            loss.backward()
            optimizer.step()
            scheduler.step()
            ema.step(policy)
            global_step += 1
            if uses_memory:
                carry = None if cpu_batch["end_of_episode"] else carry.detach()
            parts = policy.loss_parts if uses_memory else (loss.detach(), 0.0)
            n = batch["action"].shape[0]
            total, ddpm, auxiliary = loss.item(), float(parts[0]), float(parts[1])
            totals[:2] += n * np.array([total, ddpm])
            if uses_goal:
                valid = int(cpu_batch["goal_valid_mask"].sum())
                totals[2] += valid * auxiliary
                totals[3] += valid
                auxiliary_metrics = {"goal_loss": auxiliary, "effective_goal_weight": weight,
                                     "valid_goal_samples": valid}
            elif uses_past:
                totals[2] += n * auxiliary
                auxiliary_metrics = {"past_loss": auxiliary}
            else:
                auxiliary_metrics = {}
            count += n
            if global_step <= 3 or global_step % 100 == 0:
                print(json.dumps({"epoch": epoch, "step": global_step,
                                  ("total_loss" if uses_goal else "loss"): total,
                                  "ddpm_loss": ddpm, **auxiliary_metrics,
                                  "lr": scheduler.get_last_lr()[0]}), flush=True)
            if stop and index < steps_per_epoch:
                save_resume(epoch, index, totals, count, carry)
                print(json.dumps({"paused_epoch": epoch, "batch": index, "global_step": global_step}),
                      flush=True)
                return 75

        if global_step != epoch * steps_per_epoch or count != samples_per_epoch or carry is not None:
            raise RuntimeError("Sampler updates, samples, or episode boundary disagree with the protocol")
        if uses_goal:
            valid_count = int(totals[3])
            if valid_count == 0:
                raise RuntimeError("M5 completed an epoch without valid goal labels")
            auxiliary_metrics = {"goal_loss": totals[2] / valid_count, "effective_goal_weight": weight,
                                 "valid_goal_samples": valid_count}
        elif uses_past or variant == "M0":
            auxiliary_metrics = {"past_loss": totals[2] / count}
        else:
            auxiliary_metrics = {}
        refresh_memory(epoch)
        row = {"epoch": epoch, "global_step": global_step, "samples": count,
               ("total_loss" if uses_goal else "loss"): totals[0] / count,
               "ddpm_loss": totals[1] / count, **auxiliary_metrics,
               "seconds_this_session": time.monotonic() - start,
               "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated()}
        rows = []
        if log_path.exists():
            with log_path.open(newline="") as handle:
                rows = [r for r in csv.DictReader(handle) if int(r["epoch"]) < epoch]
        tmp = log_path.with_suffix(".tmp")
        with tmp.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, list(row))
            writer.writeheader()
            writer.writerows([*rows, row])
        os.replace(tmp, log_path)
        if epoch in cfg["eval_epochs"]:
            atomic_save({**header, "epoch": epoch, "ema": ema_policy.state_dict(),
                         "runtime_event_thresholds": getattr(ema_policy, "event_thresholds", None),
                         "memory_calibration_state": memory_calibration_state},
                        ckdir / f"epoch_{epoch:03d}.pt")
        totals, count, consumed_batches = np.zeros_like(totals), 0, 0
        checkpointed = (stop or epoch == 1 or epoch in cfg["eval_epochs"]
                        or epoch % cfg["resume_every_epochs"] == 0)
        if checkpointed:
            save_resume(epoch + 1, 0, totals, count)
        print(json.dumps({"epoch_complete": row}), flush=True)
        if stop and epoch < cfg["epochs"]:
            if not checkpointed:
                save_resume(epoch + 1, 0, totals, count)
            print(json.dumps({"paused_epoch": epoch + 1, "batch": 0, "global_step": global_step}),
                  flush=True)
            return 75

    (root / "logs" / f"{variant}_complete.json").write_text(
        json.dumps({"epoch": cfg["epochs"], "updates": global_step}) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
