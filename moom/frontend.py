"""Bridge an existing 16-frame VIMO feature readout to MooM's visual trunk."""

from contextlib import contextmanager
import torch
from torch.nn import functional as F


def local_condition(pose, shape):
    # The frontend describes two columns per rotation. MooM uses the first two rows.
    local = pose.reshape(-1, 24, 6)[:, 1:].reshape(-1, 2, 3).transpose(1, 2).contiguous()
    a = F.normalize(local[..., 0], dim=-1)
    b = local[..., 1]
    b = F.normalize(b - torch.einsum("bi,bi->b", a, b)[:, None] * a, dim=-1)
    matrices = torch.stack((a, b, torch.cross(a, b, dim=-1)), dim=-1)
    return torch.cat((matrices[:, :2].reshape(*shape.shape[:-1], 138), shape), dim=-1)


@contextmanager
def capture_windows(engine, human):
    """Capture windows before stitching. Requires the feature-enabled VIMO head."""
    windows = []
    saved = {}

    def body_hook(module, inputs, output):
        if (
            len(output) < 4
            or not isinstance(output[3], dict)
            or "decoder_layer6" not in output[3]
        ):
            raise ValueError(
                "Expose decoder_layer6 as output[3]['decoder_layer6'] in the frontend"
            )
        saved["u"] = output[3]["decoder_layer6"].reshape(1, 16, 1024)
        saved["shape"] = output[1].reshape(1, 16, 10)

    @torch.no_grad()
    def motion_hook(module, inputs, output):
        u = saved.pop("u")
        v = inputs[0].transpose(0, 1)
        condition = local_condition(output.transpose(0, 1), saved.pop("shape"))
        features = engine.codec.rgb(u.float().cpu(), v.float().cpu(), condition.float().cpu())
        windows.append(features[0].numpy())

    body = human.smpl_head
    layer = human.motion_module.l2
    hooks = []
    try:
        hooks.append(body.register_forward_hook(body_hook))
        hooks.append(layer.register_forward_hook(motion_hook))
        yield windows
    finally:
        for handle in hooks:
            handle.remove()
