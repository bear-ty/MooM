"""Create synthetic body, sparse pose and visual-interface inputs without private data."""

import argparse
from pathlib import Path

import numpy as np


def create(folder):
    folder.mkdir(parents=True, exist_ok=True)
    n = 90
    t = np.linspace(0, 1, n, dtype="f")
    pose = np.zeros((n, 66), dtype="f")
    pose[:, 0] = np.pi / 2
    # Start with both arms lowered. Raise the right upper arm and flex the elbow.
    lift = np.maximum(0., np.sin(np.pi * t)) ** 1.3
    pose[:, 16*3+2] = -1.35
    pose[:, 17*3+2] = 1.35 - 1.66*lift
    pose[:, 19*3+2] = (-1.32+.36*np.sin(6*np.pi*t))*lift
    pose[:, 19*3+1] = .35*lift
    beta = np.zeros(10, dtype="f")
    trans = np.zeros((n, 3), dtype="f")
    np.savez(folder / "body.npz", pose=pose, beta=beta, trans=trans, fps=30)
    idx = np.array([0, 22, 45, 67, 89])
    np.savez(folder / "anchors.npz", indices=idx, pose=pose[idx], beta=beta, frames=n, fps=30)
    # Interface check only. No camera or licensed frontend data is embedded.
    u = np.zeros((n, 1024), dtype="f")
    v = np.zeros((n, 384), dtype="f")
    cond = np.zeros((n, 148), dtype="f")
    cond[:, :138] = np.tile([1, 0, 0, 0, 1, 0], 23)
    p = np.zeros((n, 3), dtype="f")
    p[:, 2] = 0.79
    q = np.zeros((n, 4), dtype="f")
    q[:, 0] = 1
    np.savez(
        folder / "features.npz", u=u, v=v, condition=cond, root_trans=p, root_rot_quat=q, fps=30
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    create(parser.parse_args().directory)
