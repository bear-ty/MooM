"""Map aligned observation features to shared motion."""

import numpy as np
import torch
from .geometry import encode_root


def filtered_rgb_prefix(z, trans, quat, head, *, metadata=None):
    """Single-pass SG(21/21/17) on the observed G1 track, lifted back to shared z."""
    from scipy.signal import savgol_filter

    def smooth(x, window):
        x = np.asarray(x, np.float64)
        if len(x) >= 5:
            x = savgol_filter(
                x, min(window, (len(x) - 1) // 2 * 2 + 1), 3, axis=0, mode="interp"
            )
        return x.astype("f")

    quat = quat / np.linalg.norm(quat, axis=1, keepdims=True)
    signs = np.where((quat[1:] * quat[:-1]).sum(1) < 0, -1.0, 1.0)
    quat = smooth(quat * np.r_[1.0, np.cumprod(signs)][:, None], 21)
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    root = dict(root_trans=smooth(trans, 21), root_rot_quat=quat)
    if metadata is not None:
        from .geometry import heading, quaternion_matrix
        first = torch.as_tensor(quat[:1],dtype=torch.float64)
        metadata['filtered_origin_m'] = root['root_trans'][0].tolist()
        metadata['filtered_heading_rad'] = float(heading(quaternion_matrix(first))[0])
    # The G1 head is nonlinear. Lift the filtered joint angles locally using the
    # minimum-norm damped Jacobian update, initialized at the filtered shared code.
    # Process observed frames only and verify agreement in the measured DoF space.
    with torch.inference_mode(False), torch.enable_grad():
        raw_dof = head(torch.tensor(z)[None])[0].detach().numpy()
        target = torch.from_numpy(smooth(raw_dof, 17))
        values = torch.from_numpy(smooth(z, 17))
        eye = torch.eye(target.shape[-1]) * 1e-6
        with torch.no_grad():
            for block, goal in zip(values.split(16), target.split(16)):
                for _ in range(8):
                    residual = goal - head(block)
                    if residual.abs().max() < 1e-5:
                        break
                    jac = torch.func.vmap(torch.func.jacrev(head))(block)
                    step = torch.linalg.solve(
                        jac @ jac.transpose(-1, -2) + eye, residual.unsqueeze(-1)
                    )
                    block.add_((jac.transpose(-1, -2) @ step).squeeze(-1))
                if not torch.allclose(head(block), goal, atol=2e-5, rtol=0):
                    raise ValueError("Could not lift the SG-filtered G1 prefix to shared space")
    return torch.cat((values, encode_root(root)), dim=-1)
