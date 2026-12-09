"""Produce a sidecar calibration from actual M5/variant weights; never rewrite old protocols."""
import argparse
import json
from pathlib import Path
import torch
from data import EpisodeDataset, observation_meta
from models import build_policy, EVENT_VARIANTS
from memory_calibration import calibrate_policy

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", choices=EVENT_VARIANTS, default="M5")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--bootstrap", action="store_true",
        help="Explicit initialized-model diagnostic only; not a trained-feature calibration")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.checkpoint) == bool(args.bootstrap):
        parser.error("Choose exactly one trained --checkpoint or explicit --bootstrap")
    if args.output.exists():
        parser.error("Choose a new output path; existing records are preserved")
    cfg = json.loads((args.root / "configs/protocol.json").read_text())
    dataset = EpisodeDataset(args.data)
    if args.checkpoint:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if saved["model_variant"] != args.model:
            raise ValueError("Checkpoint model differs from requested calibration model")
        cfg = saved["config"]
        policy = build_policy(args.model, saved["shape_meta"], cfg)
        policy.load_state_dict(saved["ema"])
        epoch = saved.get("epoch", saved.get("next_epoch", 1) - 1)
        role = "checkpoint_ema"
    else:
        torch.manual_seed(cfg["seed"])
        policy = build_policy(args.model, observation_meta(cfg), cfg)
        policy.set_normalizer(dataset.normalizer(cfg["vision"]))
        epoch, role = 0, "initialized_bootstrap_only"
    if cfg["task"] != dataset.manifest["task"]:
        raise ValueError("Training demonstration task differs")
    policy.to(args.device)
    result = calibrate_policy(policy, dataset, cfg, model_variant=args.model,
                              epoch=epoch, weight_role=role)
    result["checkpoint"] = str(args.checkpoint) if args.checkpoint else None
    result["protocol_modified"] = False
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
