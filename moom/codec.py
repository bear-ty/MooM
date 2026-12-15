"""Frame encoders and independent calibrated humanoid heads."""

from pathlib import Path
import json
import torch
from torch import nn
from torch.nn import functional as F

LAYOUT = json.loads(Path(__file__).with_name("robots.json").read_text(encoding="utf8"))


class Residual(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(256)
        self.pad = dilation
        self.conv = nn.Conv1d(256, 256, 3, dilation=dilation)

    def forward(self, x):
        y = F.gelu(self.norm(x)).transpose(1, 2)
        return x + self.conv(F.pad(y, (self.pad, self.pad), mode="replicate")).transpose(1, 2)


class BodyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.frame_mlp = nn.Sequential(
            nn.Linear(217, 256), nn.LayerNorm(256), nn.GELU(), nn.Linear(256, 256), nn.GELU()
        )
        self.blocks = nn.Sequential(Residual(1), Residual(2))

    def forward(self, features):
        return F.layer_norm(self.blocks(self.frame_mlp(features)), (256,))


class VideoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.u_norm = nn.LayerNorm(1024)
        self.v_norm = nn.LayerNorm(384)
        self.frame = nn.Sequential(nn.Linear(1556, 512), nn.GELU(), nn.Linear(512, 256))
        self.temporal = nn.Sequential(Residual(1), Residual(2))

    def forward(self, u, v, condition):
        combined = torch.cat((self.u_norm(u), self.v_norm(v), condition), -1)
        return F.layer_norm(self.temporal(self.frame(combined)), (256,))


class Head(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.embedding = nn.Sequential(
            nn.Linear(256, 512), nn.GELU(), nn.Linear(512, 512), nn.GELU()
        )
        self.dof_adapter = nn.Sequential(
            nn.LayerNorm(512), nn.Linear(512, 192), nn.GELU(), nn.Linear(192, 512)
        )
        self.dof_norm = nn.LayerNorm(512)
        self.dof_head = nn.Linear(512, size)
        self.register_buffer("neutral_dof", torch.zeros(size))

    def forward(self, z):
        x = self.embedding(z)
        return self.dof_head(self.dof_norm(x + self.dof_adapter(x))) + self.neutral_dof


class Codec(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.smpl = BodyEncoder()
        self.rgb = VideoEncoder()
        self.decoder = nn.Module()
        self.decoder.heads = nn.ModuleDict(
            {name: Head(len(spec["joints"])) for name, spec in LAYOUT.items()}
        )
        self.load_state_dict(state, strict=True)
        self.requires_grad_(False).eval()
