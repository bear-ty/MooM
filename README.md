<h1 align="center">MooM</h1>
<h3 align="center">A Unified Multimodal Motion Engine for Heterogeneous Humanoids</h3>

<p align="center">
  <a href="https://bear-ty.github.io/bear_ty/">Tianyu Xiong</a> ·
  <a href="https://yeelou.github.io/">Yi Lu</a> ·
  <a href="https://shenqiu.njucite.cn/">Qiu Shen</a> ·
  <a href="https://cite.nju.edu.cn/People/Faculty/20190621/i5054.html">Xun Cao</a>
</p>
<p align="center">School of Electronic Science and Engineering, Nanjing University</p>
<p align="center"><a href="#run">Run</a> · <a href="#inputs">Inputs</a> · <a href="#robots">Robots</a> · <a href="#python">Python</a> · <a href="docs/VIDEO_FRONTEND.md">Video features</a></p>

![Video, SMPL, text and sparse poses feed one motion representation, illustrated with four motion examples.](assets/overview.webp)

MooM encodes observed motion, generates motion from language and fills in the gaps between poses. Reuse the same trajectory across eight humanoid decoders. A single command writes the shared motion and one joint trajectory per selected robot at 30 Hz.

## Run

Use Python 3.10 on Linux. Install PyTorch for your CPU or CUDA platform before installing the remaining packages. The reference environments used PyTorch 2.3.0 on CPU and 2.5.1 on CUDA. The neutral body model and text encoder are loaded only for inputs that require them.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel "setuptools<81"
python -m pip install torch==2.5.1
python -m pip install --no-build-isolation -r requirements.txt
unzip -n MooM-weights.zip
(cd checkpoints && sha256sum -c SHA256SUMS.txt)
```

Extract the weights archive at the repository root. Its two files are `checkpoints/moom_codec.safetensors` and `checkpoints/moom_prior.safetensors`. You can also point `--weights` to the folder that contains both files. MooM checks each file against the repository manifest before loading it.

Generate a five-second walk. Choose a new output directory for each run.

```bash
python infer.py --prompt "keep walking forward" --duration 5 --seed 99101 \
  --robots all --out outputs/walk
```

The first prompt loads [T5-3B](https://huggingface.co/google-t5/t5-3b) via Transformers. It runs on CPU and requires enough host memory for the full encoder. Use `--t5-path` for a local copy. A cached embedding bypasses the encoder. The diffusion model uses CUDA when available and accepts `--device cpu`.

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

The released prior uses the original EMA parameters, 50 DDIM steps and guidance scale 2.5. Duration defaults depend on the English instruction. Continuous walking may use up to 105 extra internal frames and retain one active interval from the same draw. A supplied prefix fixes the starting point. Local timing correction requires measurable cycles. The solver preserves generated anchor frames when smoothing their neighborhoods. A compact set of G1 foot probes guards against excessive displacement. It does not perform contact simulation.

These inference refinements and the final joint limits are intended for practical use. The paper reports its original evaluation protocol. Do not attribute results from the release pipeline to the paper tables without evaluating the change.

## Tests

```bash
python -m unittest discover -s tests -v
SMPL_MODEL=local/SMPL_NEUTRAL.pkl python -m unittest discover -s tests -v
```

Weight-dependent tests run when the files are in `checkpoints/` or the directory given by `MOOM_WEIGHTS`. The body test also requires `SMPL_MODEL`. Synthetic tests check shapes and invariants, including fixed prefixes and joint limits. They do not measure motion quality.

## Acknowledgments

MooM builds on [GEM](https://github.com/NVlabs/GENMO) and the visual feature pipeline of [TRAM](https://github.com/yufu-wang/tram). See [third-party notices](THIRD_PARTY_NOTICES.md) for component terms and external resources. GEM-derived code is subject to the [NVIDIA OneWay Noncommercial License](licenses/GEM-LICENSE).
