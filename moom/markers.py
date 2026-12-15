"""Small G1 marker model used only to measure timing and guard refinement."""

import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

SPEC = json.loads(Path(__file__).with_name("markers.json").read_text())
REST = Rotation.from_quat(SPEC["quats"]).as_matrix()
OFFSETS = np.array(SPEC["positions"])
# Conservative geometric probes in each foot frame. No vendor meshes required.
SOLES = np.array([[x, y, -0.037] for x in (-0.055, 0.013, 0.126) for y in (-0.023, 0.023)])


def kinematics(track):
    q = np.empty_like(track["dof"])
    q[:, SPEC["order"]] = track["dof"]
    positions = [track["root_trans"]]
    rotations = [Rotation.from_quat(track["root_rot_quat"][:, [1, 2, 3, 0]]).as_matrix()]
    for j, (dof, axis) in enumerate(SPEC["joints"][1:], 1):
        parent = SPEC["parents"][j]
        r = rotations[parent]
        positions.append(positions[parent] + r @ OFFSETS[j])
        child = r @ REST[j]
        if dof >= 0:
            child = child @ Rotation.from_rotvec(q[:, dof, None] * axis).as_matrix()
        rotations.append(child)
    return positions, rotations


def markers(track):
    p, r = kinematics(track)
    return np.stack(
        [p[i] + r[i] @ np.asarray(delta) for i, delta in zip(SPEC["ids"], SPEC["markers"])],
        axis=1,
    )


def floor(track):
    p, r = kinematics(track)
    return np.minimum.reduce([p[i][:, 2] + (r[i][:, 2] @ SOLES.T).min(1) for i in (6, 14)])


def yaw(track):
    r = Rotation.from_quat(track["root_rot_quat"][:, [1, 2, 3, 0]]).as_matrix()
    return np.degrees(np.unwrap(np.arctan2(r[:, 1, 0], r[:, 0, 0])))
