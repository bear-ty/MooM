"""Build all body-model quantities from the user's licensed neutral model."""

import numpy as np
import torch
from torch import nn
from .geometry import axis_matrix, quaternion, encode_root
from .codec import LAYOUT


class RootLocalSkeleton(nn.Module):
    """SMPL forward kinematics in a pelvis frame with identity root orientation."""

    def __init__(self, smpl):
        super().__init__()

        parents = smpl.parents.tolist()
        rest = smpl.J_regressor @ smpl.v_template
        shape = torch.einsum("jv,vck->jck", smpl.J_regressor, smpl.shapedirs)
        self.register_buffer("rest_offsets", rest[1:] - rest[parents[1:]])
        self.register_buffer("shape_offsets", shape[1:] - shape[parents[1:]])
        # Evaluate all joints at the same depth in one batched matrix product.
        previous, order = [0], [0]
        self.levels = []
        while len(order) < len(parents):
            children = [j for j in range(1, len(parents)) if parents[j] in previous]
            self.levels.append(
                ([j - 1 for j in children], [previous.index(parents[j]) for j in children])
            )
            order.extend(children)
            previous = children
        self.joint_order = [order.index(j) - 1 for j in range(1, len(order))]

    def forward(self, condition):
        with torch.autocast(device_type=condition.device.type, enabled=False):
            condition = condition.float()
            rows = condition[..., :138].reshape(*condition.shape[:-1], 23, 2, 3)
            third = torch.cross(rows[..., 0, :], rows[..., 1, :], dim=-1)
            local_rot = torch.cat((rows, third.unsqueeze(-2)), dim=-2)
            bones = self.rest_offsets + torch.einsum(
                "...k,jck->...jc", condition[..., -10:], self.shape_offsets
            )
            root_shape = (*condition.shape[:-1], 1)
            parent_rot = torch.eye(3, device=condition.device).expand(*root_shape, 3, 3)
            parent_pos = condition.new_zeros(*root_shape, 3)
            positions = []
            for joints, parent in self.levels:
                rotation = parent_rot[..., parent, :, :]
                parent_pos = parent_pos[..., parent, :] + (
                    rotation @ bones[..., joints, :, None]
                ).squeeze(-1)
                parent_rot = rotation @ local_rot[..., joints, :, :]
                positions.append(parent_pos)
            return torch.cat(positions, dim=-2)[..., self.joint_order, :].flatten(-2)


def sole_geometry(model):
    """Rest shape, shape derivatives and skinning data for four plantar patches."""

    v = model.v_template.numpy()
    w = model.lbs_weights.numpy()
    patches = []
    for ankle, toe in ((7, 10), (8, 11)):
        sole = (w[:, ankle] + w[:, toe] > 0.5) & (v[:, 1] < v[:, 1].min() + 0.045)
        z = v[sole, 2]
        for region in (v[:, 2] < np.quantile(z, 0.25), v[:, 2] > np.quantile(z, 0.65)):
            ids = np.flatnonzero(sole & region)
            patches.append(ids[np.argsort(v[ids, 1])[:12]])
    ids = np.concatenate(patches)
    joint_dirs = torch.einsum("jv,vck->jck", model.J_regressor, model.shapedirs)
    return (
        model.v_template[ids],
        model.shapedirs[ids],
        model.J_regressor @ model.v_template,
        joint_dirs,
        model.posedirs.reshape(207, -1, 3)[:, ids].reshape(207, -1),
        model.lbs_weights[ids],
        model.parents,
    )


@torch.inference_mode()
def human_sole_points(pose, betas, transl, model):
    """Apply standard SMPL shape and pose blend shapes and linear blend skinning."""
    from smplx.lbs import batch_rodrigues, batch_rigid_transform

    rest, shape_dirs, joints, joint_dirs, pose_dirs, weights, parents = sole_geometry(model)
    chunks = []
    for start in range(0, len(pose), 512):
        rows = slice(start, start + 512)
        beta = torch.from_numpy(betas[rows])
        rot = batch_rodrigues(torch.from_numpy(pose[rows]).reshape(-1, 3)).reshape(-1, 24, 3, 3)
        offset = (rot[:, 1:] - torch.eye(3)).reshape(len(beta), -1) @ pose_dirs
        shaped = rest + torch.einsum("bk,vck->bvc", beta, shape_dirs)
        posed = shaped + offset.reshape_as(shaped)
        joint = joints + torch.einsum("bk,jck->bjc", beta, joint_dirs)
        _, transforms = batch_rigid_transform(rot, joint, parents)
        tf = (weights @ transforms.reshape(-1, 24, 16)).reshape(len(beta), len(rest), 4, 4)
        world = (tf[:, :, :3, :3] @ posed.unsqueeze(-1)).squeeze(-1) + tf[:, :, :3, 3]
        world += torch.from_numpy(transl[rows]).float()[:, None]
        chunks.append(world.reshape(len(beta), 2, 2, 12, 3).mean(3).numpy())
    points = np.concatenate(chunks).astype(float)
    return points


def root_features(pose, betas, trans, model):
    v = model.v_template.numpy()
    dirs = model.shapedirs.numpy()
    root0 = (model.J_regressor[0] @ model.v_template).numpy()
    offsets = torch.einsum("v,vck->ck", model.J_regressor[0], model.shapedirs).numpy()
    shape = np.median(betas, axis=0)
    y = v[:, 1] + dirs[:, 1] @ shape
    soles = human_sole_points(pose, betas, trans, model)
    floor = float(np.quantile(soles[..., 2].min(axis=(1, 2)), 0.1))
    cfg = LAYOUT["g1"]
    scale = cfg["height"] / float(y.max() - y.min())
    dz = cfg["root"] - scale * ((root0 + offsets @ shape)[1] - y.min())
    pos = (trans + root0 + betas @ offsets.T).astype(np.float64)
    pos[:, 2] -= floor
    pos *= scale
    pos[:, 2] += dz
    rot = axis_matrix(torch.from_numpy(pose[:, :3].astype(np.float64)))
    native = rot @ rot.new_tensor([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    return encode_root(
        dict(root_trans=pos.astype("f"), root_rot_quat=quaternion(native).float().numpy())
    )


class BodyInput:
    def __init__(self, path):
        from smplx import SMPL

        self.model = SMPL(str(path), gender="neutral").eval().requires_grad_(False)
        # Match the reduction order used to construct the neutral joint offsets.
        threads = torch.get_num_threads()
        try:
            torch.set_num_threads(4)
            self.skeleton = RootLocalSkeleton(self.model)
        finally:
            torch.set_num_threads(threads)

    def encode(self, encoder, pose, beta, trans=None, independent=False):
        p = np.asarray(pose, dtype="f")
        if p.ndim != 2 or p.shape[1] not in (66, 72) or not len(p):
            raise ValueError("Expected axis angles [T,66] or [T,72]")
        n = len(p)
        p = np.pad(p, ((0, 0), (0, 72 - p.shape[1])))
        b = np.broadcast_to(np.asarray(beta, dtype="f"), (n, 10)).copy()
        t = np.zeros((n, 3), "f") if trans is None else np.asarray(trans, dtype="f")
        if t.shape != (n, 3) or not all(np.isfinite(z).all() for z in (p, b, t)):
            raise ValueError("Expected finite pose, beta and trans [T,3]")
        if independent and n > 1:
            return np.concatenate([self.encode(encoder, p[i : i + 1], b[i]) for i in range(n)])
        angles = torch.from_numpy(p).reshape(1, n, 24, 3)[:, :, 1:]
        local = axis_matrix(angles)[..., :2, :].reshape(1, n, 138)
        condition = torch.cat((local, torch.from_numpy(b)[None]), dim=-1)
        z = encoder(torch.cat((condition, self.skeleton(condition)), dim=-1))[0]
        return torch.cat((z, root_features(p, b, t, self.model)), -1).numpy()
