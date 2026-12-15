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
  <picture><img src="assets/paper.svg" alt="arXiv · Coming soon"></picture>
  <a href="https://bear-ty.github.io/MooM_web/"><img src="assets/project.svg" alt="Open the MooM project page"></a>
  <picture><img src="assets/citation.svg" alt="BibTeX · Coming soon"></picture>
  <a href="https://drive.google.com/drive/folders/1bEjdmtYeigti9zDaqmj64S9cztS1mApG?usp=drive_link"><img src="assets/weights.svg" alt="Download weights from Google Drive"></a>
</p>

<p align="center"><a href="#run">🚀 Quick start</a> · <a href="#inputs">Inputs</a> · <a href="#robots">🤖 Robots</a> · <a href="#python">Python</a> · <a href="docs/VIDEO_FRONTEND.md">Video features</a> · <a href="#tests">Tests</a></p>

![Video, SMPL, text and sparse poses feed one motion representation, illustrated with four motion examples.](assets/overview.webp)

**Many-to-one, one-to-Many.** MooM recovers motion from video features or SMPL motion capture and generates motion from text or sparse keyframes. Compose inputs on one timeline, then decode joint trajectories directly for up to eight humanoids at 30 Hz.

## Run

Use **Linux x86-64, Bash and Python 3.10** with `venv` and `pip`. Download the [source code](https://github.com/bear-ty/MooM) and run the following commands from the repository root.

Setup downloads [MooM checkpoints](docs/WEIGHTS.md) for **noncommercial research and evaluation only**. Review the [component licenses](#license-and-attribution) before installing.

```bash
bash scripts/setup_environment.sh
source .venv/bin/activate
```

The script creates an isolated `.venv`, installs PyTorch 2.5.1 and the Python dependencies, downloads the two MooM checkpoints from [Google Drive](https://drive.google.com/drive/folders/1bEjdmtYeigti9zDaqmj64S9cztS1mApG?usp=drive_link), verifies SHA-256 and runs the inference tests. It reuses verified weights on subsequent runs. By default it selects CUDA 12.4 on machines with a visible NVIDIA GPU and CPU elsewhere. Use `MOOM_TORCH=cpu` or `MOOM_TORCH=cu124` to override detection. Set `PYTHON=/path/to/python3.10` if needed.

**Try a five-second walk.** Choose a new output directory for each run.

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
| [Neutral SMPL](https://smpl.is.tue.mpg.de/) | Body parameters and body-based keyframes | Obtain the licensed model separately. Pass a trusted file via `--body-model`. |
| [Tracked video features](docs/VIDEO_FRONTEND.md) | Video input | Extract features separately. The release accepts NPZ inputs. |

<details>
<summary>Using a local copy of the weights or a machine without Google Drive access</summary>

Download [MooM-weights.zip](https://drive.google.com/drive/folders/1bEjdmtYeigti9zDaqmj64S9cztS1mApG?usp=drive_link) and keep it zipped. The following command still needs access to Python packages or a populated package cache.

```bash
MOOM_WEIGHTS_ZIP=/path/to/MooM-weights.zip bash scripts/setup_environment.sh
```

The expected archive SHA-256 is `1534c2b6767cd341c0ad4a9c8567e80d0ca3c4919a04419af321133493e5f091`. With the environment active, run `python scripts/download_weights.py` to check or repair the checkpoints. MooM verifies the two tensor files against the [repository manifest](checkpoints/SHA256SUMS.txt) before loading them, including when you pass a custom directory via `--weights`.

</details>

## Inputs

MooM uses one inference path. Generated timelines span 30–300 frames. The requested duration includes the prefix. Observed clips keep their input length. All arrays must be finite and frame-aligned at 30 Hz.

### Motion capture

Provide a trusted, licensed neutral SMPL model. Generate a small synthetic example locally.

```bash
python examples/inputs.py local
python infer.py --smpl local/body.npz --body-model local/SMPL_NEUTRAL.pkl \
  --robots G1 R1 --out outputs/observed
```

The NPZ contains `pose` in radians as local axis angles of shape [T,66] or [T,72], `beta` as [10] or [T,10], and `trans` in meters as [T,3] in a Z-up world. The first three pose channels give global orientation. Missing hand joints are filled with zeros. The body model supplies the skeleton and sole measurements locally.

### Sparse poses with or without text

```bash
python infer.py --keyframes local/anchors.npz --body-model local/SMPL_NEUTRAL.pkl \
  --prompt "a person waves with the right hand" --seed 31 --out outputs/wave
```

Omit the prompt for pose-only generation. Supply sorted, zero-based `indices` [K], total `frames`, `pose` [K,66 or 72] and `beta` [10] or [K,10]. Each pose is encoded independently. Alternatively provide `poses` [K,266] sampled from an existing shared sequence in place of body parameters. Pose constraints condition local pose, height and tilt. The generated trajectory may differ from a target. To place the first pose after a prefix, use absolute frame indices starting at or after the prefix length.

### Video

```bash
python infer.py --video local/features.npz --robots all --out outputs/video
```

The example tests the interface with synthetic features. For a real video, follow the [frontend guide](docs/VIDEO_FRONTEND.md) to prepare visual features and the corresponding raw G1 root estimates. The command starts at the feature boundary. Camera tracking and human reconstruction are external.

### Continue a motion

```bash
python infer.py --prefix outputs/observed/shared.npz --duration 6 \
  --prompt "keep walking forward" --robots G1 H1 --out outputs/continuation
```

The first 90 frames come from the example clip and the remaining 90 frames are generated. A prefix can also be combined with sparse poses. To keep a shorter prefix, save its first N rows under the same `shared` field. Preserve the original start of the sequence.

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

Use `--robots all` to decode all heads or omit it for G1. The website shows seven robots. The Atlas head exports numeric trajectories only here. Its visualization has not been validated.

Every run produces these files.

| File | Contents |
|---|---|
| `shared.npz` | `shared` [T,266] with 256 pose features and 10 heading-local root channels, and `fps` |
| `<robot>.npz` | `dof` [T,J] in radians, `joint_names`, `root_trans` [T,3] in meters, `root_rot_quat` [T,4] in **wxyz** order, `frame`, `fps`, `robot_name` and coordinate conventions |
| `motion.json` | Input type, output lengths, selected robots and joint-limit corrections. Generated motions also record the seed, crop offset, anchor indices and refinement settings |

World up is +Z. Reconstructed motion begins at horizontal origin with initial heading +Y. Joint order follows [robots.json](moom/robots.json) and may differ from a simulator's order. Map by joint name. Each decoder applies joint limits on export. Check the maximum adjustment in `motion.json`. Large adjustments can distort the intended motion. Validate tracking, contacts and dynamics in simulation before considering physical execution.

## Python

```python
from moom import MooM

engine = MooM(device="cpu")
motion = engine.from_text("keep walking forward", frames=150, seed=99101)
tracks = engine.decode(motion, robots=["G1", "H1"])
print(tracks["g1"]["dof"].shape)  # (150, 29)
```

Use `from_smpl`, `from_video_features`, `from_keyframes` or `compose` to produce the same shared array. Call `decode` once for the desired robots.

## Inference details

![MooM architecture with video and SMPL encoders, a shared motion representation, conditional generation and robot decoders.](assets/architecture.webp)

**Unified direct robot motion generation.** BeyondRetarget predicts robot motion directly from video. MooM extends this idea to multimodal motion recovery and generation. Each robot’s decoder reads the same pose codes and predicts its own joint angles. The root trajectory is handled separately. At inference, this avoids producing a full human trajectory solely to fit it to each robot. It also reduces the risk of losing useful input details or carrying reconstruction errors into a separate fitting step.

Training has two stages.

1. **Observation alignment.** Kinematic errors across humanoids supervise the video and SMPL encoders and the robot decoders jointly. The frozen TRAM-VIMO backbone provides visual and motion features together with estimates of local pose and body shape. The alignment loss updates only the video branch, using motion capture as its target.
2. **Conditional generation.** We freeze the encoders and decoders and train a heading-local diffusion prior. It generates motion from text, connects sparse poses and continues observed motion without first synthesizing an SMPL sequence.

The released prior uses the original EMA parameters, 50 DDIM steps and guidance scale 2.5. Duration defaults depend on the English instruction. Continuous walking may use up to 105 extra internal frames and retain one active interval from the same draw. A supplied prefix fixes the starting point. Local timing correction requires measurable cycles. The solver preserves generated anchor frames when smoothing their neighborhoods. A compact set of G1 foot probes guards against excessive displacement. It does not perform contact simulation.

These inference refinements and the final joint limits are intended for practical use. The paper reports its original evaluation protocol. Do not attribute results from the release pipeline to the paper tables without evaluating the change.

## Tests

```bash
python -m unittest discover -s tests -v
SMPL_MODEL=local/SMPL_NEUTRAL.pkl python -m unittest discover -s tests -v
```

Weight-dependent tests run when the files are in `checkpoints/` or the directory given by `MOOM_WEIGHTS`. The body test also requires `SMPL_MODEL`. Synthetic tests check shapes and invariants, including fixed prefixes and joint limits. They do not measure motion quality.

## Citation

**BibTeX · Coming soon**. The citation will appear here when the paper is available.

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
