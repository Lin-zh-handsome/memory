"""Stride-based, weighted episodic memory for the M5 spatial-goal policy."""

from dataclasses import dataclass
from math import log1p

import numpy as np
import torch

from rmbench.models import (
    ContinuousMemoryPolicy,
    EpisodeState,
    Event,
    EventAttention,
    HISTORY_DIM,
    MEMORY_CAPACITY,
)


@dataclass(frozen=True)
class MergeEvent(Event):
    time: float
    count: float = 1.0

    def merge(self, other):
        count = self.count + other.count
        left, right = self.count / count, other.count / count
        visual_score = left * self.visual_score + right * other.visual_score
        history_score = left * self.history_score + right * other.history_score
        return MergeEvent(
            visual=left * self.visual + right * other.visual,
            history=left * self.history + right * other.history,
            visual_score=visual_score / (np.linalg.norm(visual_score) + 1e-8),
            history_score=history_score / (np.linalg.norm(history_score) + 1e-8),
            time=left * self.time + right * other.time,
            protected=False,
            count=count,
        )


class OrderedMergeEvents:
    """Protect E0, admit at a fixed stride, and merge adjacent non-E0 slots."""

    def __init__(self, write_stride, records=(), last_write_time=None):
        self.write_stride = write_stride
        self.records = list(records)
        self.last_write_time = last_write_time

    def read(self, now, reference, age_scale):
        slots = [
            torch.cat((
                event.visual,
                event.history,
                reference.new_tensor([log1p(max(now - event.time, 0.0)) / age_scale, 1.0]),
            ))
            for event in self.records
        ]
        slots += [reference.new_zeros(2 * HISTORY_DIM + 2)] * (MEMORY_CAPACITY - len(slots))
        return torch.cat(slots)

    def write(self, event):
        now = int(event.time)
        if self.last_write_time is not None and now - self.last_write_time < self.write_stride:
            return False, None, None

        removed_time = None
        if len(self.records) == MEMORY_CAPACITY:
            # Maximizing the sum gives the same pair as maximizing its mean.
            # max() keeps the earliest adjacent pair in case of a tie.
            first = max(
                range(1, MEMORY_CAPACITY - 1),
                key=lambda i: sum(self.records[i].similarity(self.records[i + 1])),
            )
            left, right = self.records[first:first + 2]
            self.records[first:first + 2] = [left.merge(right)]
            removed_time = right.time

        self.records.append(MergeEvent(
            event.visual, event.history, event.visual_score, event.history_score,
            float(now), event.protected,
        ))
        self.last_write_time = now
        return True, removed_time, None

    def map_tensors(self, transform):
        return OrderedMergeEvents(
            self.write_stride,
            [event.map_tensors(transform) for event in self.records],
            self.last_write_time,
        )


@dataclass
class MergeEpisodeState(EpisodeState):
    events: OrderedMergeEvents | None = None

    def diagnostics(self):
        result = super().diagnostics()
        result["merge_count"] = result["replacement_count"]
        result["final_event_counts"] = [event.count for event in self.events.records]
        return result


class MergeEventAttention(EventAttention):
    def attention_weights(self, scores, valid):
        masked = scores.masked_fill(~valid, -torch.inf)
        safe = torch.where(valid.any(dim=-1, keepdim=True), masked, 0.0)
        return safe.softmax(dim=-1).masked_fill(~valid, 0.0)


class MergeMemoryPolicy(ContinuousMemoryPolicy):
    attention_class = MergeEventAttention

    def __init__(self, cfg, unet, **common):
        vision = cfg.get("vision", {})
        if vision.get("rgb_normalization") != "identity" or not vision.get("imagenet_norm", True):
            raise ValueError("M5-Merge requires identity RGB followed by ImageNet normalization")
        stride = cfg.get("write_stride", 8)
        if type(stride) is not int or stride < 1:
            raise ValueError("write_stride must be a positive integer")
        super().__init__(
            cfg, unet, use_events=True, use_event_attention=True,
            use_goal_aux=True, use_shared_fusion=True, use_past_aux=False, **common,
        )
        del self.event_thresholds
        self.write_stride = stride

    def _new_episode(self, diagnostics=False):
        conv, ssm = self.history_mamba.allocate_inference_cache(batch_size=1, max_seqlen=1)
        return MergeEpisodeState(
            conv, ssm, OrderedMergeEvents(self.write_stride),
            writes=[] if diagnostics else None,
        )
