"""Offline event-progress metrics; never called by the action policy runner."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
import torch
from data import EpisodeDataset, observation_meta
from models import HISTORY_DIM, build_policy
from progress_targets import ProgressTargets
from train import configure_precision, cuda_observations

def advance_features(policy, features, carry=None):
    state = policy._new_episode() if carry is None else carry
    history, cache = policy.history_sequence(features[None], (state.conv, state.ssm))
    condition = policy._advance_episode(features, history[0], cache, state)
    return condition, state

def score(prediction, labels):
    prediction, labels = np.asarray(prediction), np.asarray(labels)
    return {"samples": int(labels.size), "accuracy": float(np.mean(prediction == labels)),
            "mae": float(np.mean(np.abs(prediction - labels)))}

@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--goal-targets", type=Path, required=True)
    parser.add_argument("--epoch", type=int, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    configure_precision()
    payload = torch.load(args.experiment / f"checkpoints/M6/epoch_{args.epoch:03d}.pt",
                         map_location="cpu", weights_only=False)
    cfg = payload["config"]
    policy = build_policy("M6", payload["shape_meta"], cfg)
    policy.load_state_dict(payload["ema"])
    del payload
    policy.cuda().eval().requires_grad_(False)
    dataset = EpisodeDataset(args.data)
    labels = ProgressTargets(args.goal_targets, dataset.episodes, cfg["horizon"], cfg["n_action_steps"])
    all_rows, per_episode, retained = [], [], {}
    by_episode = {}
    for episode_index, episode in enumerate(dataset.episodes):
        ep, length = int(episode["id"]), int(episode["steps"])
        count = dataset._anchor_count(length, cfg["horizon"], cfg["n_action_steps"])
        observations = dataset.episode_observations(ep)
        predictions, cache_features, carry = [], [], None
        for start in range(0, count, cfg["batch_size"]):
            stop = min(start + cfg["batch_size"], count)
            obs = cuda_observations({k: v[start:stop] for k, v in observations.items()})
            features = policy.encode_observations(obs)
            condition, carry = advance_features(policy, features, carry)
            predictions.extend(policy.progress_head(condition[..., -HISTORY_DIM:]).argmax(-1).cpu().tolist())
            if episode_index < 4:
                cache_features.append(features.cpu())
            carry = carry.detach()
        truth = labels.labels[ep][:count]
        prediction = np.asarray(predictions, dtype=np.int64)
        by_episode[ep] = (truth, prediction)
        per_episode.append({"episode_id": ep, **score(prediction, truth)})
        if cache_features:
            retained[ep] = torch.cat(cache_features)
        all_rows.extend({"episode_id": ep, "frame": t, "label": int(y), "prediction": int(prediction[t])}
                        for t, y in enumerate(truth))
    # Leave one episode out: only elapsed frame index, no images or action history.
    max_time = max(len(v[0]) for v in by_episode.values())
    clock_counts = np.zeros((max_time, labels.num_classes), dtype=np.int64)
    for truth, _ in by_episode.values():
        clock_counts[np.arange(len(truth)), truth] += 1
    clock_prediction, clock_truth, linear_prediction = [], [], []
    for ep, (truth, _) in by_episode.items():
        other = clock_counts[:len(truth)].copy()
        other[np.arange(len(truth)), truth] -= 1
        fallback = other.sum(0).argmax()
        pred = other.argmax(-1)
        pred[other.sum(-1) == 0] = fallback
        clock_prediction.extend(pred.tolist())
        clock_truth.extend(truth.tolist())
        times = np.concatenate([np.arange(len(y)) for e, (y, _) in by_episode.items() if e != ep])
        counts = np.concatenate([y for e, (y, _) in by_episode.items() if e != ep])
        design = np.column_stack((times, np.ones(len(times))))
        slope, intercept = np.linalg.lstsq(design, counts, rcond=None)[0]
        linear_prediction.extend(np.rint(slope * np.arange(len(truth)) + intercept)
                                 .clip(0, labels.num_classes - 1).astype(np.int64).tolist())
    # Same elapsed time, same initial and final two observations; alter only past order.
    history_tests = []
    rng = np.random.default_rng(0)
    for ep, features in retained.items():
        for boundary in labels.end_frames[ep][1:3]:
            t = min(int(boundary) + 2, len(features) - 1)
            if t < 4:
                continue
            order = np.arange(t + 1)
            order[1:-2] = rng.permutation(order[1:-2])
            changed = features[torch.from_numpy(order)]
            state = None
            for start in range(0, len(changed), cfg["batch_size"]):
                condition, state = advance_features(
                    policy, changed[start:start + cfg["batch_size"]].cuda(), state)
                state = state.detach()
            shifted = int(policy.progress_head(condition[-1:, -HISTORY_DIM:]).argmax(-1))
            original = int(by_episode[ep][1][t])
            history_tests.append({"episode_id": ep, "frame": t, "label": int(labels.labels[ep][t]),
                                  "original_prediction": original, "shuffled_history_prediction": shifted,
                                  "initial_and_current_two_observations_fixed": True,
                                  "elapsed_observation_count_fixed": True})
    truth = np.asarray([r["label"] for r in all_rows])
    pred = np.asarray([r["prediction"] for r in all_rows])
    result = {
        "complete": True, "epoch": args.epoch, "weights": "EMA",
        "time": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "scope": "offline metrics on the 50 training demonstrations; not held-out validation",
        "progress": score(pred, truth), "per_episode": per_episode,
        "time_only_leave_episode_out": score(clock_prediction, clock_truth),
        "linear_time_only_leave_episode_out": score(linear_prediction, clock_truth),
        "history_order_interventions": history_tests,
        "changed_prediction_count": sum(r["original_prediction"] != r["shuffled_history_prediction"]
                                        for r in history_tests),
        "interpretation": "Compare accuracy with time-only baselines and sensitivity to matched-time history intervention; no automatic claim of causal memory use.",
        "online_policy_progress_head_calls": 0,
    }
    output = args.experiment / "analysis"
    output.mkdir(exist_ok=True)
    csv_path = output / f"progress_predictions_epoch_{args.epoch:03d}.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, ["episode_id", "frame", "label", "prediction"])
        writer.writeheader()
        writer.writerows(all_rows)
    target = output / f"progress_epoch_{args.epoch:03d}.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n")
    temporary.replace(target)
    print(json.dumps(result), flush=True)

if __name__ == "__main__":
    main()
