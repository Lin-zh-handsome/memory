"""Task-independent completed-event labels at every valid action anchor."""
from pathlib import Path
import json
import numpy as np
import torch
from data import EpisodeDataset

class ProgressTargets:
    def __init__(self, directory, episodes, horizon, n_action_steps):
        metadata = json.loads((Path(directory) / "events.json").read_text())
        by_episode = {int(ep["id"]): [] for ep in episodes}
        for event in metadata["events"]:
            episode = int(event["episode_id"])
            if episode in by_episode:
                by_episode[episode].append(event)
        self.labels, self.end_frames = {}, {}
        maxima, valid_labels = [], []
        for episode in episodes:
            episode_id, length = int(episode["id"]), int(episode["steps"])
            events = sorted(by_episode[episode_id], key=lambda row: int(row["end_frame"]))
            ends = np.asarray([int(event["end_frame"]) for event in events], dtype=np.int64)
            if not len(ends) or ends[0] <= 0 or np.any(np.diff(ends) <= 0) or ends[-1] > length:
                raise ValueError(f"Invalid completed-event boundaries for episode {episode_id}")
            # end_frame is the exclusive segment end: at t=end the event is complete.
            labels = np.searchsorted(ends, np.arange(length), side="right").astype(np.int64)
            count = EpisodeDataset._anchor_count(length, horizon, n_action_steps)
            if count <= 0:
                raise ValueError(f"No valid action anchors for episode {episode_id}")
            self.labels[episode_id], self.end_frames[episode_id] = labels, ends
            valid_labels.append(labels[:count])
            maxima.append(int(labels[:count].max()))
        self.num_classes = max(maxima) + 1
        values = np.concatenate(valid_labels)
        self.statistics = {
            "definition": "number of annotated events with end_frame <= current observation t",
            "label_fields_used": ["episode_id", "end_frame"],
            "num_classes": self.num_classes,
            "max_valid_progress_label": self.num_classes - 1,
            "valid_action_anchors": int(len(values)),
            "episodes": len(episodes),
            "events": sum(len(v) for v in self.end_frames.values()),
            "class_histogram": np.bincount(values, minlength=self.num_classes).tolist(),
            "coverage": "all valid action anchors, independent of goal_valid_mask",
        }

    def batch(self, episode_id, start, stop):
        return torch.from_numpy(self.labels[int(episode_id)][start:stop].copy())
