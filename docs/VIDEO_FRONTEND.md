# From a clip to robot motion

## Install once

Use Linux x86-64, Python 3.10 with `venv`, an NVIDIA GPU, a compatible driver, GNU tar, xz and a C++ toolchain. The build was tested with GCC 11. Obtain the neutral model from [SMPL](https://smpl.is.tue.mpg.de/) and review the [component terms](../THIRD_PARTY_NOTICES.md).

```bash
bash scripts/setup_environment.sh --video --smpl /path/to/SMPL_NEUTRAL.pkl
source .venv/bin/activate
```

This installs the core and video dependencies together. If you have already set `SMPL_MODEL` or put the file at `local/SMPL_NEUTRAL.pkl`, you can omit `--smpl`. The installer links to your local file. Keep it at that path or rerun setup with the new location.

- `.venv` runs MooM. The CLI starts `.video-venv` automatically for video processing. The latter uses PyTorch 2.3.0 with CUDA 12.1. VIMO and the camera worker load their own versions of timm.
- `local/video/` holds pinned source archives, the private CUDA build tools and video models. Setup builds DROID-SLAM and LieTorch for the first visible GPU. Use `CUDA_VISIBLE_DEVICES` to choose the GPU and `MAX_JOBS=1` on machines with limited build memory.
- Rerun setup to resume an interrupted installation. Check an existing environment with `python scripts/doctor.py --video`. All versions, download locations and file hashes are in [requirements-video.txt](../requirements-video.txt) and [video_sources.py](../scripts/video_sources.py).

<details>
<summary>Reuse local resources</summary>

Point `MOOM_VIDEO_ASSETS` at a folder with any of the following files. The installer verifies local files and fetches missing ones from the pinned sources.

```text
data/pretrain/vimo_checkpoint.pth.tar
data/pretrain/camcalib_sa_biased_l2.ckpt
data/pretrain/droid.pth
data/pretrain/sam_vit_h_4b8939.pth
assets/yolo/yolov8x.pt
ZoeD_M12_N.pt
```

To reuse source archives, place them in `local/video/downloads/` as `frontend.download`, `midas.download`, `eigen.download`, `lietorch.download`, `nvcc.download` and `cccl.download`. For the core weights use `MOOM_WEIGHTS_ZIP`.

</details>

<details>
<summary>Use an existing feature-enabled TRAM installation</summary>

Set both `MOOM_TRAM` and `MOOM_VIDEO_PYTHON` to use your existing installation. The worker expects the VIMO decoder interface described below. Set paths in the inference shell.

```bash
export MOOM_TRAM=/absolute/path/to/feature-enabled-tram
export MOOM_VIDEO_PYTHON=/absolute/path/to/video-env/bin/python
export MOOM_DETECTOR=/absolute/path/to/yolov8x.pt
export TORCH_HOME=/absolute/path/to/torch-cache
export MOOM_MIDAS="$TORCH_HOME/hub/intel-isl_MiDaS_master"
export TRAM_ZOE_REPO="$MOOM_TRAM/thirdparty/ZoeDepth"
export TRAM_CAMERA_DEPS=/absolute/path/to/camera-timm-0613
python scripts/doctor.py --video
```

The default VIMO checkpoint is `$MOOM_TRAM/data/pretrain/vimo_checkpoint.pth.tar`. Override it with `MOOM_VIMO`. Use `MOOM_VIDEO_PATH` for extra Python search paths.

</details>

## Run a clip

```bash
python infer.py --video local/input.mp4 --cache local/video-cache --robots all --out outputs/clip
```

Use a continuous shot with at least 16 frames after conversion to 30 Hz. The worker reads display timestamps, selects a persistent track and interpolates short gaps. In a scene with multiple people, use the zero-based `--person` index reported by the tracker.

The default `--camera auto` measures background motion. Select `--camera static` for a tripod or `--camera moving` to run masked DROID-SLAM and ZoeDepth. Multi-frame SPEC estimates supply the gravity direction. VIMO processes overlapping 16-frame windows. MooM combines the observations and decodes the requested robots at their own scales.

Use `--cache` to reuse completed stages between runs. This directory contains frames, masks, intermediate observations and logs. Omit the flag to use temporary storage. Use a new cache after changing calibration or frontend versions.

## Inspect a result

Open `preview.html` to compare robot trajectories. The output starts at the horizontal origin facing +Y with +Z up.

- `camera.npz` contains timestamps, frame indices, camera transforms and the estimated metric pelvis. Use `world_from_camera_R` and `world_from_camera_T` for positions and `pose_R` for orientation. A consistent gravity correction rotates the camera path as a whole. A time-varying correction applies to body orientation only.
- `motion.json` records the track, camera mode, gravity observations, scale and contact corrections. The preview shows the fixed Z = 0 plane.

## Precomputed observation track

For an existing numeric NPZ, use a single tracked person, consecutive aligned frames, 30 Hz and a gravity-aligned world. Skip the GPU frontend setup.

### Interface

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

The visual pathway smooths the root and decoded G1 joint targets, then updates the shared code with a damped Jacobian solve. All robots pass through the common contact checks and light output filter. Supply unfiltered measurements. The output uses the same initial origin and heading as generated motion and can be used with `--prefix`.
