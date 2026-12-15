"""Heading-local root motion. All quaternion arrays are scalar first."""

import math
import torch
from torch.nn import functional as F
import numpy as np
from .codec import LAYOUT


def quaternion_matrix(q):
    r, i, j, k = q.unbind(-1)
    scale = 2.0 / (q * q).sum(-1)
    entries = (
        1 - scale * (j * j + k * k),
        scale * (i * j - k * r),
        scale * (i * k + j * r),
        scale * (i * j + k * r),
        1 - scale * (i * i + k * k),
        scale * (j * k - i * r),
        scale * (i * k - j * r),
        scale * (j * k + i * r),
        1 - scale * (i * i + j * j),
    )
    return torch.stack(entries, -1).unflatten(-1, (3, 3))


def axis_matrix(v):
    angle = v.norm(dim=-1, keepdim=True)
    half = angle * 0.5
    scale = torch.where(angle < 1e-6, 0.5 - angle * angle / 48, half.sin() / angle)
    return quaternion_matrix(torch.cat((half.cos(), v * scale), -1))


def quaternion(r):
    # Pick the best-conditioned component, then resolve the double cover in time.
    a, b, c, d, e, f, g, h, i = r.flatten(-2).unbind(-1)
    root = (
        torch.stack((1 + a + e + i, 1 + a - e - i, 1 - a + e - i, 1 - a - e + i), -1)
        .clamp_min(0)
        .sqrt()
    )
    w, x, y, z = root.square().unbind(-1)
    rows = torch.stack(
        (
            w,
            h - f,
            c - g,
            d - b,
            h - f,
            x,
            d + b,
            c + g,
            c - g,
            d + b,
            y,
            f + h,
            d - b,
            c + g,
            f + h,
            z,
        ),
        -1,
    )
    q = (rows.reshape(-1, 4, 4) / (2 * root.clamp_min(0.1)[..., None]))[
        torch.arange(len(r)), root.argmax(-1)
    ]
    q = torch.where(q[:, :1] < 0, -q, q)
    signs = torch.where((q[1:] * q[:-1]).sum(-1) < 0, -1.0, 1.0)
    return q * torch.cat((q.new_ones(1), signs)).cumprod(0)[:, None]


def heading(r):
    f, l = r[..., :2, 0], r[..., :2, 1]
    h = torch.where(
        (f.square().sum(-1) > 1e-6)[..., None], f, torch.stack((l[..., 1], -l[..., 0]), -1)
    )
    return torch.atan2(h[..., 1], h[..., 0])


def turn(yaw):
    c, s = yaw.cos(), yaw.sin()
    z = torch.zeros_like(c)
    return torch.stack((c, -s, z, s, c, z, z, z, z + 1), -1).reshape(-1, 3, 3)


def rotate(v, yaw):
    x, y = v.unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    return torch.stack((c * x - s * y, s * x + c * y), -1)


def encode_root(root):
    ref = LAYOUT["g1"]
    p = torch.as_tensor(root["root_trans"], dtype=torch.float64)
    r = quaternion_matrix(torch.as_tensor(root["root_rot_quat"], dtype=torch.float64))
    yaw = heading(r)
    delta = torch.diff(yaw, prepend=yaw[:1])
    dyaw = torch.atan2(delta.sin(), delta.cos())
    v = torch.diff(p[:, :2], dim=0, prepend=p[:1, :2]) * (30 / ref["height"])
    tilt = (turn(-yaw) @ r)[:, :2].flatten(1)
    z = (p[:, 2:3] - ref["root"]) / ref["height"]
    return torch.cat((rotate(v, -yaw), z, dyaw[:, None], tilt), -1).float()


def decode(features, codec, name):
    f = torch.as_tensor(features, dtype=torch.float32)
    spec = LAYOUT[name]
    q = codec.decoder.heads[name](f[None, :, :256])[0].detach().numpy()
    local = f[:, 256:].double()
    yaw = torch.cat((local.new_zeros(1), local[1:, 3])).cumsum(0) + math.pi / 2
    delta = rotate(local[1:, :2], yaw[1:]) / 30
    xy = torch.cat((delta.new_zeros(1, 2), delta)).cumsum(0) * spec["height"]
    z = f[:, 258:259] * spec["height"] + spec["root"]
    a, b = local[:, 4:7], local[:, 7:10]
    a = F.normalize(a, dim=-1)
    b = F.normalize(b - (a * b).sum(-1, keepdim=True) * a, dim=-1)
    tilt = torch.stack((a, b, torch.cross(a, b, dim=-1)), -2)
    rot = (turn(yaw - heading(tilt)) @ tilt).float()
    if not torch.allclose(torch.linalg.det(rot), torch.ones(len(f)), atol=1e-4):
        raise ValueError("Degenerate root orientation")
    pos = torch.cat((xy.float(), z), -1).numpy()
    pos[:, 2] += spec["offset"]
    return dict(
        dof=q,
        root_trans=pos,
        root_rot_quat=quaternion(rot).numpy(),
        joint_names=np.array(spec["joints"]),
        robot_name=name,
        frame=np.arange(len(q)),
        fps=30,
        coordinate_frame="world_zup",
        quaternion_convention="wxyz",
    )
