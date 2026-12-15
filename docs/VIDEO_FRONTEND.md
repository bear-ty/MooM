# From tracked video to MooM

The input to `python infer.py --video` is a numeric NPZ. Use a single tracked person, consecutive aligned frames, 30 Hz and a gravity-aligned world. Raw MP4 files require a separate estimator and camera pipeline. Start from [TRAM](https://github.com/yufu-wang/tram) and follow its installation and checkpoint instructions. Use [DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM) in the frontend environment for moving-camera estimation when applicable.

## Interface

| Array | Shape | Meaning |
|---|---|---|
| `root_trans` | [T,3] | Unfiltered G1 root location in meters with world +Z up |
| `root_rot_quat` | [T,4] | Matching G1 root quaternions in scalar-first order (w,x,y,z) |
| `z` | [T,256] | Stitched output of the MooM video adapter |
| `fps` | scalar | 30 |

The root arrays must describe the same person, camera solution, frame interval and G1 body convention as the observations. Camera translation alone is insufficient. For a posed human root, first convert the observed pelvis and orientation into a gravity-aligned world, scale horizontal displacements and vertical offsets by G1 height relative to subject height, and express the local axes as +X forward, +Y left, +Z up. For a neutral standing pose the G1 root is about 0.7923 m above ground and body height is about 1.3228 m. A raw optical camera quaternion cannot be used in place of the root quaternion.

## Adapter on individual VIMO windows

For the feature-enabled VIMO head used in this work, `moom.frontend.capture_windows` records the SMPL head's last decoder features and the motion readout for every 16-frame window. Attach it to the model that owns `smpl_head` and `motion_module.l2` around your existing frontend forward calls.

```python
import numpy as np
from moom import MooM
from moom.frontend import capture_windows

engine = MooM()
with capture_windows(engine, human) as windows:
    run_frontend_for_one_track()  # Your existing forward calls.

# Keep the identical frame selection used by your frontend when stitching roots.
z = np.stack([windows[window_id][local_id] for window_id, local_id in kept_frames])
assert len(z) == len(g1_translation) == len(g1_quaternion_wxyz)
np.savez("track.npz", z=z, root_trans=g1_translation,
         root_rot_quat=g1_quaternion_wxyz, fps=30)
```

Here `human`, the frontend calls, the frame map `kept_frames`, and world-root arrays come from your frontend. The stock inference output may omit the hidden states. The hook expects the following interface.

- `smpl_head` output at index 3 exposes a dictionary with `decoder_layer6` [16,1024] and output at index 1 contains the 10 shape coefficients per frame.
- The input to `motion_module.l2` is sequence-first with 384 features. Its output describes 24 rotations with six values each. The helper removes the global rotation and forms 23 local row-6D rotations plus shape.
- Call the adapter before stitching. Keep one output per source frame. Do not concatenate repeated overlaps.

For a single already aligned feature window, you can pass `u` [T,1024], `v` [T,384], and `condition` [T,148] together in place of `z`. Supply the same root arrays. Applying the temporal adapter to a full concatenated stream can change window boundaries.

## Decode

```bash
python infer.py --video track.npz --robots all --out outputs/video
```

The visual pathway smooths the root and decoded G1 joint targets once. It then updates the shared code with a damped Jacobian solve. Supply unfiltered measurements. The output uses the same initial origin and heading as generated motion and can be used with `--prefix`.
