"""Future joint/gripper deltas: training-only labels, independent of task events."""
import numpy as np
import torch

class MotionTrendTargets:
    def __init__(self, dataset, horizon=128):
        self.horizon = int(horizon)
        self.deltas = {}
        total = []
        for episode in dataset.episodes:
            q = np.asarray(dataset._load(episode["id"], "state"), dtype=np.float32)
            if q.ndim != 2 or q.shape[1] != 14 or len(q) < 2:
                raise ValueError("Expected a chronological [T,14] expert state array")
            values = np.diff(q, axis=0)
            if not np.isfinite(values).all():
                raise ValueError("Non-finite expert motion delta")
            self.deltas[int(episode["id"])] = values
            total.append(values)
        all_deltas = np.concatenate(total)
        raw_std = all_deltas.std(axis=0, dtype=np.float64)
        constant = raw_std <= 1e-8
        self.scale = np.where(constant, 1.0, raw_std).astype(np.float32)
        self.statistics = {
            "horizon": self.horizon, "action_dimensions": 14,
            "definition": "delta_q[t+i] = state[t+i+1] - state[t+i]",
            "source": "expert state.npy only; no simulator state or event labels",
            "normalization": "divide each delta dimension by population std across training demonstrations; no centering/clipping",
            "training_delta_steps": int(len(all_deltas)),
            "raw_std": raw_std.tolist(), "scale": self.scale.tolist(),
            "constant_dimensions": np.flatnonzero(constant).tolist(),
            "constant_dimension_handling": "std <= 1e-8 uses scale 1; zero targets remain zero",
            "validity": "t+i+1 < demonstration state length",
        }

    def batch(self, episode_id, start, stop):
        values = self.deltas[int(episode_id)]
        indices = np.arange(start, stop)[:, None] + np.arange(self.horizon)[None, :]
        valid = indices < len(values)
        target = values[indices.clip(0, len(values)-1)] / self.scale
        target[~valid] = 0
        return {"trend_target": torch.from_numpy(np.ascontiguousarray(target)),
                "trend_valid_mask": torch.from_numpy(valid)}
