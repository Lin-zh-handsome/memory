"""Two-stream FiLM in the twelve residual blocks of the M5 action denoiser."""
import torch
from torch import nn

from diffusion_policy.model.diffusion.conv1d_components import (
    Conv1dBlock, Downsample1d, Upsample1d,
)
from diffusion_policy.model.diffusion.positional_embedding import SinusoidalPosEmb


class DecoupledGatedResBlock1D(nn.Module):
    """Local FiLM after the first normalization, gated memory after the second."""

    def __init__(self, in_channels, out_channels, *, stage, loc_cond_dim, mem_dim,
                 gate_in_dim, gate_hidden_dim, use_memory, use_mem_gate,
                 kernel_size, n_groups):
        super().__init__()
        self.stage = stage
        self.use_memory = use_memory
        self.use_mem_gate = use_memory and use_mem_gate
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.gn1 = nn.GroupNorm(n_groups, out_channels)
        self.loc_cond_encoder = nn.Sequential(nn.Mish(), nn.Linear(loc_cond_dim, 2 * out_channels))
        self.act1 = nn.Mish()
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=kernel_size // 2)
        self.gn2 = nn.GroupNorm(n_groups, out_channels)
        if self.use_memory:
            self.mem_cond_encoder = nn.Linear(mem_dim, 2 * out_channels)
            nn.init.normal_(self.mem_cond_encoder.weight, std=0.02)
            nn.init.zeros_(self.mem_cond_encoder.bias)
        if self.use_mem_gate:
            self.mem_gate = nn.Sequential(
                nn.Linear(gate_in_dim, gate_hidden_dim), nn.SiLU(),
                nn.Linear(gate_hidden_dim, out_channels),
            )
            nn.init.normal_(self.mem_gate[2].weight, std=0.02)
            nn.init.zeros_(self.mem_gate[2].bias)
        self.act2 = nn.Mish()
        self.residual_conv = (nn.Conv1d(in_channels, out_channels, 1)
                              if in_channels != out_channels else nn.Identity())

    def forward(self, x, loc_feat, c_mem, gate_feat, gate_log=None):
        h = self.gn1(self.conv1(x))
        scale, bias = self.loc_cond_encoder(loc_feat).unsqueeze(-1).chunk(2, dim=1)
        h = self.act1(scale * h + bias)
        h = self.gn2(self.conv2(h))
        if self.use_memory:
            delta_gamma, beta = self.mem_cond_encoder(c_mem).unsqueeze(-1).chunk(2, dim=1)
            gate = 1.0
            if self.use_mem_gate:
                gate = self.mem_gate(gate_feat).sigmoid().unsqueeze(-1)
                if gate_log is not None:
                    gate_log.append((self.stage, gate.detach().mean(dim=-2)))
            h = h * (1.0 + gate * delta_gamma) + gate * beta
        return self.act2(h) + self.residual_conv(x)


class DecoupledGatedUnet1D(nn.Module):
    """Consume the original two observations, Mamba history and fused goal once supplied."""

    def __init__(self, input_dim, obs_feature_dim, visual_dim, history_dim, n_obs_steps,
                 down_dims=(512, 1024, 2048), diffusion_step_embed_dim=128,
                 kernel_size=5, n_groups=8, cond_predict_scale=True,
                 mem_source="hz", mem_stages=("mid", "deep"), use_mem_gate=True,
                 gate_hidden_dim=64, deep_vis_drop_prob=0.15):
        super().__init__()
        stages = ("shallow", "mid", "deep")
        if n_obs_steps != 2 or len(down_dims) != 3 or not cond_predict_scale:
            raise ValueError("DG-FiLM expects two observations, three scales and scale/bias FiLM")
        if mem_source not in ("hz", "z_only") or not set(mem_stages).issubset(stages):
            raise ValueError("Invalid DG-FiLM memory source or stage")
        if not 0.0 <= deep_vis_drop_prob <= 1.0:
            raise ValueError("deep_vis_drop_prob must be in [0, 1]")
        self.obs_feature_dim = obs_feature_dim
        self.visual_dim = visual_dim
        self.history_dim = history_dim
        self.mem_source = mem_source
        self.deep_vis_drop_prob = deep_vis_drop_prob
        self.record_gates = False
        self.gate_log = []
        loc_dim = n_obs_steps * obs_feature_dim + (history_dim if mem_source == "z_only" else 0)
        mem_dim = history_dim if mem_source == "z_only" else 2 * history_dim
        self.visual_norm = nn.LayerNorm(visual_dim)
        self.loc_summary = nn.Sequential(nn.Linear(loc_dim, 128), nn.LayerNorm(128), nn.SiLU())
        d = diffusion_step_embed_dim
        self.diffusion_step_encoder = nn.Sequential(
            SinusoidalPosEmb(d), nn.Linear(d, 4 * d), nn.Mish(), nn.Linear(4 * d, d),
        )

        def block(in_ch, out_ch, stage):
            return DecoupledGatedResBlock1D(
                in_ch, out_ch, stage=stage, loc_cond_dim=d + loc_dim, mem_dim=mem_dim,
                gate_in_dim=d + 128 + mem_dim, gate_hidden_dim=gate_hidden_dim,
                use_memory=stage in mem_stages, use_mem_gate=use_mem_gate,
                kernel_size=kernel_size, n_groups=n_groups,
            )

        dims = (input_dim, *down_dims)
        self.down_modules = nn.ModuleList()
        for i, stage in enumerate(stages):
            src, dst = dims[i:i + 2]
            self.down_modules.append(nn.ModuleList([
                block(src, dst, stage), block(dst, dst, stage),
                nn.Identity() if stage == "deep" else Downsample1d(dst),
            ]))
        self.mid_modules = nn.ModuleList([block(dims[-1], dims[-1], "deep") for _ in range(2)])
        self.up_modules = nn.ModuleList()
        for i in (1, 0):
            src, dst = down_dims[i + 1], down_dims[i]
            self.up_modules.append(nn.ModuleList([
                block(2 * src, dst, stages[i]), block(dst, dst, stages[i]), Upsample1d(dst),
            ]))
        self.final_conv = nn.Sequential(
            Conv1dBlock(dims[1], dims[1], kernel_size=kernel_size, n_groups=n_groups),
            nn.Conv1d(dims[1], input_dim, 1),
        )

    def split_condition(self, global_cond):
        """Keep qpos untouched. Share one dropout decision across both frames and all deep blocks."""
        o, h = self.obs_feature_dim, self.history_dim
        prev, curr, history, goal = global_cond.split((o, o, h, h), dim=-1)
        v = self.visual_dim
        v0, q0 = self.visual_norm(prev[..., :v]), prev[..., v:]
        v1, q1 = self.visual_norm(curr[..., :v]), curr[..., v:]
        extra = (history,) if self.mem_source == "z_only" else ()
        c_mem = goal if extra else torch.cat((history, goal), dim=-1)
        c_loc = torch.cat((v0, q0, v1, q1, *extra), dim=-1)
        c_deep = c_loc
        if self.training and self.deep_vis_drop_prob > 0:
            keep = (torch.rand(len(c_loc), 1, device=c_loc.device)
                    >= self.deep_vis_drop_prob).to(c_loc.dtype)
            c_deep = torch.cat((v0 * keep, q0, v1 * keep, q1, *extra), dim=-1)
        return c_loc, c_deep, c_mem

    def forward(self, sample, timestep, local_cond=None, global_cond=None, **kwargs):
        if local_cond is not None or global_cond is None:
            raise ValueError("DG-FiLM receives M5 conditions via global_cond only")
        c_loc, c_deep, c_mem = self.split_condition(global_cond)
        t = torch.as_tensor(timestep, device=sample.device).expand(len(sample))
        e = self.diffusion_step_encoder(t)
        loc = torch.cat((e, c_loc), dim=-1)
        deep = loc if c_deep is c_loc else torch.cat((e, c_deep), dim=-1)
        gate_feat = torch.cat((e, self.loc_summary(c_loc), c_mem), dim=-1)
        log = self.gate_log if self.record_gates else None
        x = sample.transpose(1, 2)
        skips = []
        for first, second, down in self.down_modules:
            cond = deep if first.stage == "deep" else loc
            x = first(x, cond, c_mem, gate_feat, log)
            x = second(x, cond, c_mem, gate_feat, log)
            skips.append(x)
            x = down(x)
        for block in self.mid_modules:
            x = block(x, deep, c_mem, gate_feat, log)
        for first, second, up in self.up_modules:
            x = torch.cat((x, skips.pop()), dim=1)
            x = first(x, loc, c_mem, gate_feat, log)
            x = second(x, loc, c_mem, gate_feat, log)
            x = up(x)
        return self.final_conv(x).transpose(1, 2)
