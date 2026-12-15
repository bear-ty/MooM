"""MooM command line. Pass a single observation, a text prompt or a timeline."""

import argparse
from pathlib import Path
import json
import numpy as np
import torch
from moom import MooM, LAYOUT
from moom.engine import robot_ids


def read(path):
    with np.load(path, allow_pickle=False) as data:
        if "fps" in data and float(data["fps"]) != 30:
            raise ValueError("Expected 30 Hz inputs")
        return {k: data[k] for k in data.files if k != "fps"}


def generate(model, args):
    if args.smpl or args.video:
        data = read(args.smpl or args.video)
        if args.smpl:
            return model.from_smpl(data["pose"], data["beta"], data["trans"])
        return model.from_video_features(
            **{
                k: data[k]
                for k in ("u", "v", "z", "condition", "root_trans", "root_rot_quat")
                if k in data
            }
        )
    frames = round(args.duration * 30) if args.duration is not None else None
    prefix = read(args.prefix)["shared"] if args.prefix else None
    indices = poses = None
    if args.keyframes:
        data = read(args.keyframes)
        indices = data["indices"]
        if "poses" in data:
            poses = data["poses"]
        else:
            poses = model.keyposes(data["pose"], data["beta"])
        if frames is None and "frames" in data:
            frames = int(data["frames"])
    embedding = np.load(args.embedding, allow_pickle=False) if args.embedding else None
    return model.compose(
        frames=frames,
        prefix=prefix,
        indices=indices,
        poses=poses,
        prompt=args.prompt,
        embedding=embedding,
        seed=args.seed,
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group()
    source.add_argument(
        "--video", type=Path, help="Aligned visual features and a world root (NPZ)"
    )
    source.add_argument(
        "--smpl", type=Path, help="Body pose, shape and world translation (NPZ)"
    )
    cli.add_argument("--prompt", help="English instruction, also used to infer timing")
    cli.add_argument(
        "--embedding",
        type=Path,
        help="Cached text tokens (50 x 1024 NPY) for the same instruction",
    )
    cli.add_argument(
        "--keyframes", type=Path, help="Sparse pose targets and frame indices (NPZ)"
    )
    cli.add_argument("--prefix", type=Path, help="Previous shared.npz, optionally trimmed")
    cli.add_argument(
        "--duration", type=float, help="Total generation length in seconds including any prefix"
    )
    cli.add_argument(
        "--robots", nargs="+", default=["G1"], help="Space-separated robot names, or all"
    )
    cli.add_argument("--seed", type=int)
    cli.add_argument(
        "--weights", type=Path, help="Directory containing the two safetensors files"
    )
    cli.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    cli.add_argument(
        "--t5-path", default="google-t5/t5-3b", help="Text encoder name or local directory"
    )
    cli.add_argument(
        "--body-model", type=Path, help="Licensed neutral SMPL model for body poses"
    )
    cli.add_argument("--out", type=Path, required=True, help="A new directory to write")
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Output already exists. Choose a new directory.")
    if (args.video or args.smpl) and any(
        x is not None
        for x in (args.keyframes, args.prefix, args.prompt, args.embedding, args.duration)
    ):
        cli.error("Encode the observation first, then continue its shared.npz with --prefix")
    if not any(
        (args.video, args.smpl, args.keyframes, args.prefix, args.prompt, args.embedding)
    ):
        cli.error("Supply motion or text")
    if args.duration is not None and (
        not np.isfinite(args.duration) or not 1 <= args.duration <= 10
    ):
        cli.error("Duration must be between 1 and 10 seconds")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    try:
        robots = robot_ids(args.robots)
        model = MooM(args.weights, args.device, args.body_model, args.t5_path)
        shared = generate(model, args)
        tracks = model.decode(shared, robots)
    except (KeyError, ValueError, FileNotFoundError) as exc:
        cli.error(str(exc))
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out / "shared.npz", shared=shared, fps=30)
    for name, result in tracks.items():
        np.savez_compressed(args.out / (name + ".npz"), **result)
        spec = LAYOUT[name]
        q = result["dof"]
        delta = model.info["limits"][name]["max_adjustment_rad"]
        print(
            f"{spec['name']:12} {len(q)} frames, {q.shape[1]} joints, max adjustment {delta:.5f} rad"
        )
    info = dict(model.info, frames=len(shared), robots=robots, fps=30, prompt=args.prompt)
    (args.out / "motion.json").write_text(
        json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print("Saved", args.out)


if __name__ == "__main__":
    main()
