"""Training-only calibration from the same model and actual last-admitted-event gate."""
import copy
import numpy as np
import torch
from torch.nn import functional as F

def validate_fresh_protocol(cfg, variant, *, resuming=False):
    """Keep legacy resumes unchanged; require explicit new experiment contracts."""
    if resuming:
        return
    vision = cfg.get("vision", {})
    if vision.get("rgb_normalization") != "identity":
        raise ValueError("Fresh training requires explicit rgb_normalization=identity; legacy checkpoints keep their saved normalizer.")
    if vision.get("weights") == "r3m" and vision.get("norm_type") != "frozen_batchnorm":
        raise ValueError("New R3M training requires reviewed norm_type=frozen_batchnorm; legacy GroupNorm checkpoints remain loadable.")
    if variant in ("M3", "M4", "M5", "memory_only") and not cfg.get("memory_calibration", {}).get("enabled"):
        raise ValueError("Fresh event-memory training requires current-model replay calibration, not fixed untrained-M3 thresholds.")

def apply_checkpoint_memory(policy, payload, key="runtime_event_thresholds"):
    value = payload.get(key)
    if value is not None:
        if set(value) != {"visual", "history"} or not all(np.isfinite(float(v)) for v in value.values()):
            raise ValueError("Invalid checkpoint memory thresholds")
        policy.event_thresholds = {k: float(v) for k, v in value.items()}

def replay_embeddings(episodes, thresholds, *, include_indices=False):
    # Call the production event gate/eviction rather than implement another gate.
    from models import OrderedEvents, Event
    scores = {"visual": [], "history": []}
    rows = []
    for episode_id, visual, history in episodes:
        memory = OrderedEvents((thresholds["visual"], thresholds["history"]))
        comparisons = []
        written = []
        replaced = 0
        for t, (v, h) in enumerate(zip(visual, history)):
            previous = memory.records[-1].time if memory.records else None
            event = Event(torch.from_numpy(v), torch.from_numpy(h), v, h, t, t == 0)
            accepted, removed, similarity = memory.write(event)
            if similarity is not None:
                scores["visual"].append(similarity[0])
                scores["history"].append(similarity[1])
            if accepted:
                written.append(t)
            replaced += removed is not None
            if include_indices:
                comparisons.append(previous)
        row = {"episode_id": int(episode_id), "observations": len(visual),
               "writes": len(written), "write_rate": len(written) / len(visual),
               "replacements": replaced,
               "initial_retained": bool(memory.records and memory.records[0].protected)}
        if include_indices:
            row.update(written_indices=written, compared_to_indices=comparisons)
        rows.append(row)
    return scores, rows

def fit_replay_thresholds(episodes, quantile=.2, max_refinements=8):
    if not 0 < quantile < 1 or max_refinements < 1:
        raise ValueError("Invalid calibration settings")
    # Adjacent pairs are an initial guess only; final statistics replay the real gate.
    initial = {name: np.concatenate([np.einsum("ij,ij->i", value[:-1], value[1:])
               for _, v, h in episodes for value in [(v if name == "visual" else h)]
               if len(value) > 1]) for name in ("visual", "history")}
    thresholds = {k: float(np.quantile(v, quantile)) for k, v in initial.items()}
    trace = []
    converged = False
    for _ in range(max_refinements):
        scores, _ = replay_embeddings(episodes, thresholds)
        proposal = {k: float(np.quantile(v, quantile)) for k, v in scores.items()}
        trace.append(proposal.copy())
        converged = max(abs(proposal[k] - thresholds[k]) for k in thresholds) <= 1e-7
        thresholds = proposal
        if converged:
            break
    scores, rows = replay_embeddings(episodes, thresholds)
    if not all(np.isfinite(v) for v in thresholds.values()):
        raise ValueError("Nonfinite threshold")
    rates = [r["write_rate"] for r in rows]
    result = {"method": "current_model_latest_admitted_replay_v1",
              "event_thresholds": thresholds, "quantile": quantile,
              "refinements": len(trace), "converged": converged,
              "threshold_trace": trace, "episodes": rows,
              "write_rate_median": float(np.median(rates)),
              "write_rate_min": float(min(rates)), "write_rate_max": float(max(rates)),
              "score_pairs": len(scores["visual"]),
              "warnings": (["All observed frames were admitted; selectivity is not established."]
                           if min(rates) == 1 else [])}
    return result

@torch.inference_mode()
def calibrate_policy(policy, dataset, cfg, *, model_variant, epoch, weight_role):
    options = cfg.get("memory_calibration", cfg.get("event_threshold_calibration", {}))
    n = min(options.get("train_episodes", 8), len(dataset.episodes))
    indices = np.linspace(0, len(dataset.episodes) - 1, n, dtype=int)
    device = next(policy.parameters()).device
    modes = {m: m.training for m in policy.modules()}
    episodes = []
    try:
        policy.eval()
        for i in indices:
            ident = dataset.episodes[i]["id"]
            observations = {k: (v.to(device, dtype=torch.float32).div(255)
                if v.dtype == torch.uint8 else v.to(device))
                for k, v in dataset.episode_observations(ident).items()}
            features = policy.encode_observations(observations)
            history, _ = policy.history_sequence(features[None])
            visual, historical = policy.event_features(features, history[0])
            episodes.append((ident,
                F.normalize(visual.float(), dim=-1).cpu().numpy(),
                F.normalize(historical.float(), dim=-1).cpu().numpy()))
        result = fit_replay_thresholds(episodes,
            quantile=options.get("quantile", options.get("adjacent_cosine_quantile", .2)),
            max_refinements=options.get("max_refinements", 8))
    finally:
        for module, training in modes.items():
            module.training = training
    result.update(model_variant=model_variant, trained_epoch=int(epoch),
                  weight_role=weight_role, train_episode_ids=[int(x[0]) for x in episodes],
                  evaluation_data_used=False)
    return result


def append_calibration_log(path, results):
    import json
    with path.open("a") as handle:
        handle.write(json.dumps(results) + "\n")
