# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-OneWay-Noncommercial
"""GEM-derived attention, specialized for a single unpadded MooM timeline.
See licenses/GEM-LICENSE and licenses/GEM-ATTRIBUTIONS.md.
"""

import math
import numpy as np
import torch
from torch import nn


class FeedForward(nn.Module):
    def __init__(self, final=False):
        super().__init__()
        hidden = 512 if final else 2048
        self.fc1 = nn.Linear(512, hidden)
        self.act = nn.GELU(approximate="none" if final else "tanh")
        self.fc2 = nn.Linear(hidden, 266 if final else 512)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class MotionAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(512, 512)
        self.key = nn.Linear(512, 512)
        self.value = nn.Linear(512, 512)
        self.proj = nn.Linear(512, 512)
        rates = 1.0 / (10000 ** (torch.arange(0, 64, 2).float() / 64))
        angles = torch.outer(torch.arange(300).float(), rates)
        self.register_buffer("rotation", angles.repeat_interleave(2, dim=-1), persistent=False)

    def rotate(self, z):
        phi = self.rotation[: z.size(-2)]
        even, odd = z.unflatten(-1, (32, 2)).unbind(-1)
        orthogonal = torch.stack((-odd, even), -1).flatten(-2)
        return z * phi.cos() + orthogonal * phi.sin()

    def forward(self, x):
        def project(layer):
            return layer(x).unflatten(-1, (8, 64)).transpose(1, 2)

        q, k = self.rotate(project(self.query)), self.rotate(project(self.key))
        scores = torch.einsum("bhic,bhjc->bhij", q, k) / 8
        y = torch.einsum("bhij,bhjc->bhic", scores.softmax(-1), project(self.value))
        return self.proj(y.transpose(1, 2).reshape_as(x))


def gate():
    return nn.Parameter(torch.zeros(1, 1, 512))


class MotionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(512, eps=1e-6)
        self.norm2 = nn.LayerNorm(512, eps=1e-6)
        self.attn = MotionAttention()
        self.mlp = FeedForward()
        self.gate_msa, self.gate_mlp = gate(), gate()

    def forward(self, x):
        x = x + self.gate_msa * self.attn(self.norm1(x))
        return x + self.gate_mlp * self.mlp(self.norm2(x))


class TextBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm2 = nn.LayerNorm(512, eps=1e-6)
        self.norm3 = nn.LayerNorm(512, eps=1e-6)
        self.cross_attn = nn.MultiheadAttention(512, 8, batch_first=True)
        self.mlp = FeedForward()
        self.gate_cross_attn, self.gate_mlp = gate(), gate()

    def forward(self, x, text):
        x = x + self.gate_cross_attn * self.cross_attn(self.norm2(x), text, text)[0]
        return x + self.gate_mlp * self.mlp(self.norm3(x))


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_timestep = nn.Module()
        self.embed_timestep.time_embed = nn.Sequential(
            nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, 512)
        )
        self.embed_text = nn.Linear(1024, 512)
        self.add_cond_linear = nn.Linear(778, 512)
        self.blocks = nn.ModuleList(MotionBlock() for _ in range(8))
        self.text_encoder_layers = nn.ModuleList(TextBlock() for _ in range(8))
        self.final_layer = FeedForward(final=True)

    def forward(self, noisy, time, context, text):
        x = self.add_cond_linear(
            torch.cat((context + self.embed_timestep.time_embed(time), noisy), -1)
        )
        for align, block in zip(self.text_encoder_layers, self.blocks):
            x = block(align(x, text))
        return self.final_layer(x)


def schedule():
    """Cosine noise schedule, respaced from 1000 to 50 DDIM steps."""

    def alpha(i):
        return math.cos((i / 1000 + 0.008) / 1.008 * math.pi / 2) ** 2

    full = np.cumprod([1 - min(1 - alpha(i + 1) / alpha(i), 0.999) for i in range(1000)])
    steps = np.rint(np.linspace(0, 999, 50)).astype(int)
    selected = full[steps]
    beta = 1 - selected / np.r_[1.0, selected[:-1]]
    cumulative = (1 - beta).cumprod()
    coefficients = np.stack(
        (np.sqrt(1 / cumulative), np.sqrt(1 / cumulative - 1), np.r_[1.0, cumulative[:-1]]), -1
    )
    return steps.tolist(), torch.tensor(coefficients, dtype=torch.float32)


def channels(mask):
    pose, orientation, velocity = mask.split(1, dim=-1)
    return torch.cat(
        (
            pose.expand(-1, -1, 256),
            velocity,
            velocity,
            orientation,
            velocity,
            orientation.expand(-1, -1, 6),
        ),
        -1,
    )


class Prior(nn.Module):
    def __init__(self, state, device):
        super().__init__()
        self.net = Denoiser()
        self.fusion = nn.Sequential(
            nn.Linear(269, 256), nn.SiLU(), nn.Linear(256, 512, bias=False)
        )
        for key in ("positions", "mean", "std"):
            self.register_buffer(key, torch.empty_like(state[key]))
        self.load_state_dict(state, strict=True)
        self.steps, weights = schedule()
        self.register_buffer("weights", weights, persistent=False)
        # Keep the reference parameter flags for identical CPU attention kernels.
        # sample() disables autograd for the entire denoising loop.
        self.eval().to(device)

    @torch.no_grad()
    def sample(self, token, clean, mask, seed):
        n = len(clean)
        device = self.mean.device
        initial = torch.randn((n, 266), generator=torch.Generator().manual_seed(int(seed)))
        x = initial[None].to(device)
        groups = torch.as_tensor(mask, device=device)[None].repeat(2, 1, 1)
        visible = channels(groups)
        targets = torch.as_tensor(clean, device=device)[None]
        fixed = torch.where(visible, (targets - self.mean) / self.std, 0.0)
        context = self.fusion(torch.cat((fixed, groups.float()), -1)) * groups.any(
            -1, keepdim=True
        )
        tokens = torch.as_tensor(token, device=device)[None]
        text = self.net.embed_text(
            torch.cat((torch.zeros_like(tokens), tokens))
        ) + self.positions[:50].transpose(0, 1)
        for i in reversed(range(50)):
            time = self.positions[self.steps[i] : self.steps[i] + 1].expand(2, -1, -1)
            noisy = torch.where(visible, fixed, x)
            uncond, cond = self.net(noisy, time, context, text).chunk(2)
            pred = uncond + 2.5 * (cond - uncond)
            inv, scale, prev = self.weights[i]
            eps = (inv * x - pred) / scale
            x = pred * prev.sqrt() + (1 - prev).sqrt() * eps
        out = (x * self.std + self.mean)[0].cpu()
        out[0, [256, 257, 259]] = 0.0
        if not torch.isfinite(out).all():
            raise FloatingPointError("Nonfinite diffusion output")
        return out.numpy()
