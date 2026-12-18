"""Keep the M5 observation, event memory, goal head, loss and sampling paths."""
from rmbench.models import ContinuousMemoryPolicy, HISTORY_DIM

from .unet_dgfilm import DecoupledGatedUnet1D


class DGFiLMMemoryPolicy(ContinuousMemoryPolicy):
    def __init__(self, cfg, unet, **common):
        super().__init__(
            cfg, unet, use_events=True, use_event_attention=True,
            use_goal_aux=True, use_shared_fusion=True, use_past_aux=False, **common,
        )
        self.model = DecoupledGatedUnet1D(
            input_dim=self.action_dim, obs_feature_dim=self.obs_feature_dim,
            visual_dim=self.visual_dim, history_dim=HISTORY_DIM, n_obs_steps=self.n_obs_steps,
            **unet, **cfg.get("dgfilm", {}),
        )
