"""The six CPU implementation checks required by the M5-Merge specification."""

import argparse
import copy
import json
from math import cos, sin
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

from rmbench.data import CAMERA_KEY, EpisodeDataset, observation_meta
from rmbench.models import Event, HISTORY_DIM, MERGE_VARIANT, build_policy
from variants.m5_merge.models import OrderedMergeEvents


def subset(obs, start, stop):
    return {key: value[start:stop] for key, value in obs.items()}


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        torch.set_num_threads(3)
        # The existing goal-target loader is invoked from the training script.
        sys.path.append(str(Path(__file__).resolve().parents[2] / "rmbench"))
        from goal_targets import GoalTargets

        dataset = EpisodeDataset(cls.args.data)
        production = json.loads(cls.args.protocol.read_text())
        goal_targets = GoalTargets(cls.args.targets, dataset.episodes, (9, 512))
        cls.episode = next(
            ep["id"] for ep in dataset.episodes if ep["steps"] >= 129
            and goal_targets.batch(ep["id"], 0, 64)["goal_valid_mask"].any()
            and goal_targets.batch(ep["id"], 64, 128)["goal_valid_mask"].any()
        )
        cls.obs = {
            name: value.float().div(255) if value.dtype == torch.uint8 else value
            for name, value in subset(dataset.episode_observations(cls.episode), 0, 129).items()
        }
        cls.labels = goal_targets
        fixture = copy.deepcopy(production)
        fixture["unet"].update(down_dims=[32, 64], diffusion_step_embed_dim=16)
        fixture["num_inference_steps"] = 2
        cls.policy = build_policy(MERGE_VARIANT, observation_meta(fixture), fixture)
        cls.policy.set_normalizer(dataset.normalizer(production["vision"]))

    def test_1_rgb_scale(self):
        self.policy.eval()
        image = torch.full((1, 3, 96, 96), 0.5)
        normalized = self.policy.normalizer[CAMERA_KEY].normalize(image)
        features = self.policy.obs_encoder.key_transform_map[CAMERA_KEY](normalized)
        torch.testing.assert_close(features[0, :, 0, 0],
                                   torch.tensor([0.06550218, 0.19642857, 0.41777778]),
                                   rtol=0, atol=1e-6)

    def test_2_stride_and_protected_count(self):
        memory = OrderedMergeEvents(8)
        admitted = []
        raw_visual = []
        for t in range(200):
            visual = np.zeros(HISTORY_DIM, dtype=np.float32)
            history = np.zeros(HISTORY_DIM, dtype=np.float32)
            visual[:2] = cos(t / 137), sin(t / 137)
            history[:2] = cos(t / 175), sin(t / 175)
            event = Event(torch.from_numpy(visual), torch.from_numpy(history),
                          visual, history, t, t == 0)
            if memory.write(event)[0]:
                admitted.append(t)
                raw_visual.append(event.visual)
            self.assertEqual(memory.records[0].time, 0.0)
            self.assertTrue(memory.records[0].protected)
            self.assertEqual(memory.records[0].count, 1.0)
            self.assertLessEqual(len(memory.records), 8)
        self.assertEqual(admitted, list(range(0, 200, 8)))
        self.assertEqual(len(admitted), 25)
        self.assertEqual(sum(event.count for event in memory.records[1:]), 24)
        self.assertEqual(memory.last_write_time, 192)
        for event in memory.records:
            self.assertAlmostEqual(np.linalg.norm(event.visual_score), 1.0, delta=1e-5)
            self.assertAlmostEqual(np.linalg.norm(event.history_score), 1.0, delta=1e-5)
        torch.testing.assert_close(
            sum(event.count * event.visual for event in memory.records), sum(raw_visual),
        )

    def goal_step(self, start, carry=None):
        labels = self.labels.batch(self.episode, start, start + 64)
        condition, _, carry = self.policy.segment_condition(subset(self.obs, start, start + 64), carry)
        loss = self.policy.goal_loss(condition[:, -HISTORY_DIM:],
                                     labels["goal_feature"], labels["goal_valid_mask"])
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        return carry

    def test_3_goal_gradient_and_detach(self):
        self.policy.train()
        self.policy.zero_grad(set_to_none=True)
        carry = self.goal_step(0)
        for layer in (self.policy.goal_latent, self.policy.event_attention,
                      self.policy.history_mamba, self.policy.obs_encoder):
            gradients = [p.grad for p in layer.parameters() if p.grad is not None]
            self.assertTrue(gradients)
            self.assertTrue(all(torch.isfinite(grad).all() for grad in gradients))
            self.assertTrue(any(torch.count_nonzero(grad) for grad in gradients))
        carry = carry.detach()
        self.assertEqual(carry.events.last_write_time, 56)
        tensors = [carry.conv, carry.ssm, carry.previous_feature, carry.condition]
        tensors.extend(tensor for e in carry.events.records for tensor in (e.visual, e.history))
        self.assertTrue(all(tensor.grad_fn is None and not tensor.requires_grad for tensor in tensors))
        self.policy.zero_grad(set_to_none=True)
        carry = self.goal_step(64, carry)
        self.assertGreater(sum(e.count for e in carry.events.records), len(carry.events.records))
        self.policy.zero_grad(set_to_none=True)

    @torch.no_grad()
    def test_4_segment_matches_online(self):
        self.policy.eval()
        offline, online = [], []
        carry = None
        for start in (0, 64, 128):
            condition, _, carry = self.policy.segment_condition(subset(self.obs, start, start + 64), carry)
            offline.append(condition)
        self.policy.reset_memory([0])
        for t in range(129):
            self.policy.update_observation(subset(self.obs, t, t + 1), [0])
            online.append(self.policy._online[0].condition)
        max_error = (torch.cat(offline) - torch.stack(online)).abs().max().item()
        self.assertLess(max_error, 1e-5)
        self.assertEqual(torch.cat(offline).shape, (129, 1564))
        summary, = self.policy.memory_diagnostics([0])
        self.assertEqual(summary["write_count"], 17)
        self.assertEqual(summary["merge_count"], 9)
        self.assertEqual(sum(summary["final_event_counts"]), 17)
        print(f"segment_online_max_abs_error={max_error:.8g}", flush=True)

    @torch.no_grad()
    def test_5_causal_read(self):
        self.policy.eval()
        cut = 77
        altered = {key: values.clone() for key, values in self.obs.items()}
        altered[CAMERA_KEY][cut:] = 1.0 - altered[CAMERA_KEY][cut:]

        def trace(obs):
            rows = []
            with self.policy.event_attention.register_forward_pre_hook(
                    lambda _module, inputs: rows.append(inputs[1])):
                condition, _, _ = self.policy.segment_condition(obs)
            return condition, torch.cat(rows)

        original, memory = trace(self.obs)
        changed, other_memory = trace(altered)
        self.assertTrue(torch.equal(original[:cut], changed[:cut]))
        self.assertTrue(torch.equal(memory[:cut], other_memory[:cut]))
        self.assertFalse(torch.equal(original[cut:], changed[cut:]))
        empty = self.policy.event_attention(torch.zeros(1, 782), torch.zeros(1, 8 * 514))
        self.assertTrue(torch.equal(empty, torch.zeros_like(empty)))

    @torch.no_grad()
    def test_6_policy_predicts_without_auxiliary_head(self):
        self.policy.eval()
        self.assertFalse(hasattr(self.policy, "past_head"))
        self.policy.reset_memory([0, 1])
        self.policy.update_observation(subset(self.obs, 0, 2), [0, 1])
        head = self.policy.goal_head
        del self.policy.goal_head
        try:
            action = self.policy.predict_stream([0, 1])["action"]
        finally:
            self.policy.goal_head = head
        self.assertEqual(tuple(action.shape), (2, 8, 14))
        self.assertTrue(torch.isfinite(action).all())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    Contracts.args = parser.parse_args()
    case = unittest.defaultTestLoader.loadTestsFromTestCase(Contracts)
    result = unittest.TextTestRunner(stream=sys.stdout, verbosity=2).run(case)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
