"""MooM command line. Pass a single observation, a text prompt or a timeline."""

import argparse
from pathlib import Path
import json
import numpy as np
import torch
from moom import MooM, LAYOUT
from moom.engine import robot_ids


from moom.inputs import generate
from moom.preview import build
import os
import tempfile

def main():
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group()
    source.add_argument(
        "--video", type=Path, help="MP4/MOV or aligned world-feature NPZ"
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
        "--t5-path", default=os.environ.get("MOOM_T5","google-t5/t5-3b"), help="Text encoder name or local directory"
    )
    cli.add_argument(
        "--body-model", type=Path, help="Licensed neutral SMPL model for body poses"
    )
    cli.add_argument("--out", type=Path, required=True, help="A new directory to write")
    cli.add_argument('--camera',choices=['auto','static','moving'],default='auto')
    cli.add_argument('--person',type=int,help='Track number in descending observation count')
    cli.add_argument('--cache',type=Path,help='Private video cache for resuming stages')
    cli.add_argument('--prefix-seconds',type=float,help='Keep the first N seconds of the prefix')
    cli.add_argument('--hard-anchors',action='store_true',help='Pin shared pose, tilt and height at supplied frames')
    cli.add_argument('--no-preview',action='store_true',help='Skip offline HTML rendering')
    args = cli.parse_args()
    if args.prefix_seconds is not None and not args.prefix:
        cli.error('Use --prefix-seconds with --prefix')
    if args.hard_anchors and not args.keyframes:
        cli.error('Use --hard-anchors with --keyframes')
    if args.cache and args.cache.resolve().is_relative_to(args.out.resolve()):
        cli.error('Choose a cache separate from the output directory')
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
        model = MooM(args.weights or os.getenv("MOOM_WEIGHTS"), args.device, args.body_model, args.t5_path)
        shared = generate(model, args)
        history = None
        if args.prefix and args.prefix.name == 'shared.npz':
            previous = args.prefix.parent/'corrections.npz'
            if previous.is_file():
                history = previous
        tracks = model.decode(shared, robots, history=history)
    except (KeyError, ValueError, TypeError, IndexError, RuntimeError, FloatingPointError, OverflowError, OSError) as exc:
        cli.error(str(exc))
    from moom.archive import write
    args.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent,prefix='.moom-') as tmp:
        stage = Path(tmp)/'motion'
        stage.mkdir()
        write(stage,model,shared,tracks,args.prompt)
        if not args.no_preview:
            build(stage,tracks)
        if args.out.exists():
            cli.error('Output already exists. Choose a new directory.')
        stage.rename(args.out)
    for name,result in tracks.items():
        print(f"{LAYOUT[name]['name']:12} {len(shared)} frames, {result['dof'].shape[1]} joints, "
              f"max adjustment {model.info['limits'][name]['max_adjustment_rad']:.5f} rad, "
              f"{model.info['contacts'][name]['status']}")
    for msg in model.info.get('warnings',[]):
        print("Warning:",msg)
    print("Saved", args.out)
    if (args.out/'preview.html').exists():
        print("Open",args.out/'preview.html')


if __name__ == "__main__":
    main()
