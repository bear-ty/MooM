<h1 align="center">MooM</h1>
<h3 align="center">A Unified Multimodal Motion Engine for Heterogeneous Humanoids</h3>

<p align="center">
  <a href="https://bear-ty.github.io/bear_ty/">Tianyu Xiong</a> ·
  <a href="https://yeelou.github.io/">Yi Lu</a> ·
  <a href="https://shenqiu.njucite.cn/">Qiu Shen</a> ·
  <a href="https://cite.nju.edu.cn/People/Faculty/20190621/i5054.html">Xun Cao</a>
</p>
<p align="center">School of Electronic Science and Engineering, Nanjing University</p>
<p align="center">
  <a href="https://arxiv.org/abs/2612.26521"><img src="assets/paper.svg" alt="arXiv · 2612.26521"></a>
  <a href="https://bear-ty.github.io/MooM_web/"><img src="assets/project.svg" alt="Open the MooM project page"></a>
  <a href="#citation"><img src="assets/citation.svg" alt="BibTeX · Cite MooM"></a>
  <a href="https://drive.google.com/drive/folders/1bEjdmtYeigti9zDaqmj64S9cztS1mApG?usp=drive_link"><img src="assets/weights.svg" alt="Download weights from Google Drive"></a>
</p>

<p align="center"><a href="#run">🚀 Quick start</a> · <a href="#inputs">Inputs</a> · <a href="#robots">🤖 Robots</a> · <a href="#python">Python</a> · <a href="docs/VIDEO_FRONTEND.md">MP4 setup</a> · <a href="#tests">Tests</a></p>

![Video, SMPL, text and sparse poses feed one motion representation, illustrated with four motion examples.](assets/overview.webp)

**Many-to-one, one-to-Many.** MooM recovers motion from video or SMPL motion capture and generates motion from text or sparse keyframes. Compose inputs on one timeline, then decode joint trajectories directly for up to eight humanoids at 30 Hz.

## Run

Use **Linux x86-64, Bash and Python 3.10** with `venv` and `pip`. Run the commands from the [repository root](https://github.com/bear-ty/MooM).

**Install MooM** for text, keyframes, motion capture, continuation and precomputed video features.

```bash
bash scripts/setup_environment.sh
source .venv/bin/activate
```

**For MP4 input**, use the following command for a first install or to add video to an existing installation. Have an NVIDIA GPU, a C++ compiler and your licensed [neutral SMPL model](https://smpl.is.tue.mpg.de/) ready.

```bash
bash scripts/setup_environment.sh --video --smpl /path/to/SMPL_NEUTRAL.pkl
source .venv/bin/activate
```

Setup creates the project environment, selects CUDA or CPU, downloads and verifies the [MooM checkpoints](docs/WEIGHTS.md) and runs the tests. The video option also installs a separate worker, builds the CUDA extensions and downloads the [video models](docs/VIDEO_FRONTEND.md). Use the same `.venv` for every input.

**Generate a 3.2-second wave.** This example uses five bundled keyframes and just the two MooM checkpoints.

```bash
python infer.py --keyframes examples/wave_keys.npz --seed 31 --robots all --out outputs/first
```

Open `outputs/first/preview.html` in a browser. Switch robot, slow down or scrub the front and side views. The grid stays at world Z = 0. Orange dots mark foot probes. Try `examples/squat_keys.npz` for a squat. Choose a new output directory for each run.

**Try a five-second walk.** This command also needs T5-3B.

```bash
python infer.py --prompt "keep walking forward" --duration 5 --seed 99101 \
  --robots all --out outputs/walk
```

Look in `outputs/walk/` for the shared motion, one NPZ per robot and a `motion.json` summary. Use `--robots G1` to export just one robot.

### 📦 Resources

| Resource | When you need it | How to obtain it |
|---|---|---|
| [MooM codec and prior](docs/WEIGHTS.md) | All inference | The setup script installs both under `checkpoints/`. |
| [T5-3B](https://huggingface.co/google-t5/t5-3b) | Text prompts | Transformers fetches this large encoder on first use. Allow about 11 GB of disk space and enough host RAM to run it on CPU. Use `--t5-path` for a local model or supply precomputed embeddings. |
| [Neutral SMPL](https://smpl.is.tue.mpg.de/) | SMPL parameters, body keyframes and MP4 | Put the licensed file in `local/SMPL_NEUTRAL.pkl`, pass `--body-model` during inference or reuse the file linked by video setup. |
| [Optional MP4 frontend](docs/VIDEO_FRONTEND.md) | Video files | Use `--video` during setup. Prepared NPZ tracks run in the core environment. |

<details>
<summary>Using a local copy of the weights or a machine without Google Drive access</summary>

Set `PYTHON=/path/to/python3.10` to select the interpreter. Use `MOOM_TORCH=cpu` or `MOOM_TORCH=cu124` to select the core PyTorch build.

Download [MooM-weights.zip](https://drive.google.com/drive/folders/1bEjdmtYeigti9zDaqmj64S9cztS1mApG?usp=drive_link) and keep it zipped. The following command still needs access to Python packages or a populated package cache.

```bash
MOOM_WEIGHTS_ZIP=/path/to/MooM-weights.zip bash scripts/setup_environment.sh
```

The expected archive SHA-256 is `1534c2b6767cd341c0ad4a9c8567e80d0ca3c4919a04419af321133493e5f091`. With the environment active, run `python scripts/download_weights.py` to check or repair the checkpoints. MooM verifies the two tensor files against the [repository manifest](checkpoints/SHA256SUMS.txt) before loading them, including when you pass a custom directory via `--weights`.

</details>

## Inputs

All outputs use **30 Hz**. Generate 1–10 seconds at a time, including any prefix. MooM resamples SMPL sequences and video files automatically. Supply precomputed features and shared prefixes at 30 Hz.

### Motion capture

With your neutral SMPL model in place, generate a short example and decode it for two humanoids.

```bash
python examples/inputs.py local
python infer.py --smpl local/body.npz \
  --robots G1 R1 --out outputs/observed
```

The NPZ contains `pose` in radians as local axis angles of shape [T,66] or [T,72], `beta` as [10] or [T,10], and `trans` in meters as [T,3] in a Z-up world. The first three pose channels give global orientation. Missing hand joints are filled with zeros. Use `--body-model /path/to/SMPL_NEUTRAL.pkl` to select a different neutral model. You can also use `poses`, `betas` and `transl`. A numeric scalar `fps`, string `up_axis` (Y or Z) and `units` (m, cm or mm) control conversion.

### Sparse poses with or without text

```bash
python infer.py --keyframes local/anchors.npz \
  --prompt "a person waves with the right hand" --seed 31 --out outputs/wave
```

Omit the prompt for pose-only generation. Supply sorted, zero-based `indices` [K], total `frames`, `pose` [K,66 or 72] and `beta` [10] or [K,10]. Each pose is encoded independently. Alternatively provide `poses` [K,266] sampled from an existing shared sequence in place of body parameters. Pose constraints guide local pose, height and tilt. To place the first pose after a prefix, use absolute frame indices starting at or after the prefix length.

To specify time directly, replace `indices` with `seconds`. Two anchors cannot map to the same output frame. Use `--hard-anchors` only when a shared target must be pinned. This pins pose, height and tilt in shared space. Robot joint limits still apply. Inspect per-anchor errors in `motion.json`. At a splice, leave roughly 12–18 frames before a new target if the pose changes sharply.

### Video

Run a continuous shot through the [MP4 frontend](docs/VIDEO_FRONTEND.md).

```bash
python infer.py --video input.mp4 --cache local/video-cache --robots all --out outputs/video
```

MooM tracks the subject, estimates camera motion and recovers a gravity-aligned world trajectory. Open `outputs/video/preview.html` to compare the robots. `camera.npz` contains camera transforms and timestamps. Use `--camera static` for a fixed camera, or pass `--video track.npz` for precomputed observations.

### Continue a motion

```bash
python infer.py --prefix outputs/observed/shared.npz --duration 6 \
  --prompt "keep walking forward" --robots G1 H1 --out outputs/continuation
```

The first 90 frames come from the example clip and the remaining 90 frames are generated. Use `--prefix-seconds 1.5` to keep the first 45 frames. Keep `corrections.npz` beside `shared.npz` for an exact replay of the exported robot prefix. You can also continue the bundled walking prefix with just the MooM checkpoints.

```bash
python infer.py --prefix examples/walk_prefix.npz --duration 5 --seed 613 --out outputs/next
```

### Precomputed language features

Pass `--embedding tokens.npy` for a float32 array of shape [50,1024]. Use the final encoder state from T5-3B with maximum length 50 and zeroed padding. If the prompt is also supplied, its wording informs timing and the embedding provides the language condition. Keep them paired.

## Robots

| CLI name | Output stem | Joints |
|---|---|---:|
| G1 | g1 | 29 |
| R1 | r1 | 26 |
| GR1-T1 | gr1t1_without_hand | 32 |
| GR2-V3 | gr2v3_8_7_dummy_hand | 29 |
| H1 | h1_with_hand_without_hand | 21 |
| T1_Serial | t1_serial | 23 |
| Tienkung | tienkung | 20 |
| Atlas_V4 | atlas_v4 | 30 |

Use `--robots all` to decode all heads or omit it for G1. The interactive preview covers seven robots. Atlas_V4 exports numeric trajectories.

Every run produces these files.

| File | Contents |
|---|---|
| `shared.npz` | `shared` [T,266] with 256 pose features and 10 heading-local root channels, and `fps` |
| `<robot>.npz` | `dof` [T,J] in radians, `joint_names`, `root_trans` [T,3] in meters, `root_rot_quat` [T,4] in **wxyz** order, `frame`, `fps`, `robot_name` and coordinate conventions |
| `motion.json` | Input type, output lengths, selected robots and joint-limit corrections. Generated motions also record the seed, crop offset, anchor indices and refinement settings |
| `corrections.npz` | Shared reference and final robot arrays for motion continuation |
| `preview.html` | Offline player for supported robots. Use `--no-preview` to skip it. |
| `camera.npz` | Camera transforms, frame timestamps and estimated pelvis trajectory for MP4 input |

World up is +Z. Reconstructed motion starts at the horizontal origin facing +Y. Match simulator joints by name using [robots.json](moom/robots.json). Check tracking and contacts in simulation before hardware playback.

## Python

```python
from moom import MooM

engine = MooM(device="cpu")
motion = engine.from_text("keep walking forward", frames=150, seed=99101)
tracks = engine.decode(motion, robots=["G1", "H1"])
print(tracks["g1"]["dof"].shape)  # (150, 29)
```

Use `from_smpl`, `from_video`, `from_video_features`, `from_keyframes` or `compose` to produce the same shared array. Pass that array directly to `decode` to use the source observations, including SMPL sole positions. Replay the final trajectory from the exported robot file.

## Inference details

![MooM architecture with video and SMPL encoders, a shared motion representation, conditional generation and robot decoders.](assets/architecture.webp)

**Unified direct robot motion generation.** MooM takes an end-to-end approach to learning a shared space for multimodal motion recovery and generation. Each robot uses one decoder to map both recovered and generated pose codes directly to joint angles. The root trajectory is handled separately. At inference, this avoids producing a full human trajectory solely to fit it to each robot. It also reduces the risk of losing useful input details or carrying reconstruction errors into a separate fitting step.

Training has two stages.

1. **Observation alignment.** Kinematic errors across humanoids supervise the video and SMPL encoders and the robot decoders jointly. The frozen TRAM-VIMO backbone provides visual and motion features together with estimates of local pose and body shape. The alignment loss updates only the video branch, using motion capture as its target.
2. **Conditional generation.** We freeze the encoders and decoders and train a heading-local diffusion prior. It generates motion from text, connects sparse poses and continues observed motion without first synthesizing an SMPL sequence.

### Motion refinement

- **Timing and transitions.** The original EMA prior uses 50 DDIM steps and a guidance scale of 2.5. MooM selects a duration from the prompt, aligns walking cycles and blends transitions from an observed prefix. Use `--duration` to set the output length.
- **Foot contact.** Each robot uses its own kinematics and joint limits. For SMPL input, heel and forefoot observations guide the robot’s feet at changing support heights. Other inputs use foot height and speed to estimate support.
- **Final smoothing.** A light seven-frame filter runs after contact refinement. It preserves sequence boundaries, keyframes and the exported prefix, and adapts its strength during fast motion and foot contact.

The release uses these refinements by default. See `motion.json` for contact intervals, joint limits and filter settings.

## Tests

```bash
python -m unittest discover -s tests -v
SMPL_MODEL=local/SMPL_NEUTRAL.pkl python -m unittest discover -s tests -v
```

The suite covers inference, motion continuation, contact handling, joint limits and filtering. Set `SMPL_MODEL` for the body tests. To check the video installation, run `python scripts/doctor.py --video`.

## Citation

```bibtex
@misc{xiong2026moomunifiedmultimodalmotion,
  title={MooM: A Unified Multimodal Motion Engine for Heterogeneous Humanoids},
  author={Tianyu Xiong and Yi Lu and Qiu Shen and Xun Cao},
  year={2026},
  eprint={2612.26521},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2612.26521},
}
```

## License and attribution

The authors license their original MooM code and documentation under [CC BY-NC 4.0](LICENSE). When sharing or adapting those materials, credit the [MooM authors](https://github.com/bear-ty/MooM), link to the [license](https://creativecommons.org/licenses/by-nc/4.0/) and indicate changes.

| Component | Applicable terms |
|---|---|
| GEM-derived implementation in [`moom/prior.py`](moom/prior.py) | [NVIDIA OneWay Noncommercial License](licenses/GEM-LICENSE) and [upstream attributions](licenses/GEM-ATTRIBUTIONS.md) |
| Separately distributed MooM checkpoints | **Noncommercial research and evaluation only** under the archive notice. See [weights and data sources](docs/WEIGHTS.md). |
| Third-party code, datasets, robot assets, diagrams and source imagery | Excluded from the CC grant. See [third-party notices](THIRD_PARTY_NOTICES.md) for the applicable terms. |

Each component retains its own terms when used together.

## Acknowledgments

We thank the teams behind [GEM](https://github.com/NVlabs/GENMO), [TRAM](https://github.com/yufu-wang/tram), [SMPL](https://smpl.is.tue.mpg.de/) and [T5](https://huggingface.co/google-t5/t5-3b). The training data sources include [BEDLAM](https://bedlam.is.tue.mpg.de/), [Human3.6M](https://vision.imar.ro/human3.6m/description.php) and [HumanML3D](https://github.com/EricGuo5513/HumanML3D).
