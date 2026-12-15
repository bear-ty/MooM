# MooM inference checkpoints

[Google Drive folder](https://drive.google.com/drive/folders/1bEjdmtYeigti9zDaqmj64S9cztS1mApG?usp=drive_link) · [SHA-256 manifest](../checkpoints/SHA256SUMS.txt) · [Third-party notices](../THIRD_PARTY_NOTICES.md)

## Terms

The `NOTICE.txt` in `MooM-weights.zip` limits use of both checkpoints to **noncommercial research and evaluation**. The repository’s CC BY-NC 4.0 license covers the authors’ original code and documentation text only. It does not grant rights to these weights, training data or third-party models.

The archive also includes the [NVIDIA OneWay Noncommercial License](../licenses/GEM-LICENSE) and [GEM attributions](../licenses/GEM-ATTRIBUTIONS.md). The motion prior uses a GEM adaptation. No upstream GEM checkpoint is bundled. Retain all accompanying notices and check the applicable terms before sharing any material.

## Contents and data sources

| File | Role | Training sources |
|---|---|---|
| `moom_codec.safetensors` | Encodes observed motion and decodes joint trajectories for eight humanoids | [BEDLAM](https://bedlam.is.tue.mpg.de/license.html) and [Human3.6M](https://vision.imar.ro/human3.6m/eula.php) |
| `moom_prior.safetensors` | Generates motion from text or sparse poses and continues observed sequences | [HumanML3D](https://github.com/EricGuo5513/HumanML3D), with underlying sources including [AMASS](https://amass.is.tue.mpg.de/license.html) and KIT-ML |

The download contains learned parameters and inference constants. It excludes the training datasets, fitted human sequences, text embeddings, body models, visual backbone checkpoints and robot meshes. Obtain any external resources you need directly from their providers under their respective terms. See the [README](../README.md) and the [video frontend guide](VIDEO_FRONTEND.md).

## Verification and intended use

The [installer](../scripts/download_weights.py) checks the archive hash and both tensor hashes before installation. It also extracts the notices into `checkpoints/`. The archive SHA-256 is `1534c2b6767cd341c0ad4a9c8567e80d0ca3c4919a04419af321133493e5f091`.

Outputs are kinematic reference motions at 30 Hz. Joint limits alone do not guarantee balance, contact stability or successful tracking. Evaluate these properties in simulation for the target robot. The eight decoder heads include numeric Atlas output, whose visualization remains unvalidated. The release applies inference refinements documented in the [README](../README.md#inference-details).
