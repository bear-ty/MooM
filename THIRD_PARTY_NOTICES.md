# Components and external resources

[CC BY-NC 4.0](LICENSE) covers the MooM authors’ original source code and documentation text. The grant excludes GEM-derived code, externally distributed checkpoints, third-party components, datasets, robot assets and figures. Keep the original license and attribution notices with the components they cover. The [checkpoint guide](docs/WEIGHTS.md) lists the terms that accompany the two separately hosted model files.

## Software and models

- **[NVIDIA GEM](https://github.com/NVlabs/GENMO)**. The transformer in `moom/prior.py` adapts the GEM architecture for a single timeline, MooM motion channels and condition fusion. Its original attribution and the [complete license](licenses/GEM-LICENSE) are included along with [upstream attributions](licenses/GEM-ATTRIBUTIONS.md). The NVIDIA terms restrict covered uses to noncommercial research and evaluation. The weights archive also carries these notices. It contains the trained MooM parameters and no upstream GEM checkpoint.
- **[TRAM](https://github.com/yufu-wang/tram)** and **[DROID-SLAM](https://github.com/princeton-vl/DROID-SLAM)**. The visual adapter interfaces with TRAM-style observation features. See the [TRAM MIT notice](licenses/TRAM-LICENSE). Visual estimation and camera tracking run separately. Obtain the upstream implementations, checkpoints and permissions from their publishers. No visual backbone, SLAM model or tracker is included.
- **[PyTorch3D](https://github.com/facebookresearch/pytorch3d)**. For rotation conversion routines, see the BSD notice in [the upstream attribution file](licenses/GEM-ATTRIBUTIONS.md). The same file includes the OpenAI guided-diffusion notice.
- **[SMPL](https://smpl.is.tue.mpg.de/modellicense.html)** and **[smplx](https://github.com/vchoutas/smplx/blob/main/LICENSE)**. Review the terms of the Python package before setup. The neutral model has separate registration and licensing requirements. Provide your own model for body-parameter inputs. The code computes the skeleton and foot geometry from that local file. No human mesh, shape basis, joint regressor or licensed model file is distributed here. Only load trusted model files.
- **[T5-3B](https://huggingface.co/google-t5/t5-3b)**. Transformers resolves this external encoder on first use of a text prompt unless a local path or an embedding is supplied. The model card lists Apache-2.0.
- **Humanoid assets**. The repository contains joint labels, ranges and small numerical kinematic descriptions for inference. Meshes, simulator environments, robot description files and tracking policies are excluded. Obtain any additional assets and permissions separately from the relevant providers.
- **G1 kinematics**. The G1 entries in `moom/robots.json` and numerical transforms in `moom/markers.json` were extracted from the 29-DoF [Unitree G1 description distributed with GMR](https://github.com/YanjieZe/GMR/tree/master/assets/unitree_g1). The conversion selects kinematic information and omits geometry. See the [Unitree BSD notice](licenses/UNITREE-G1-LICENSE) and [GMR notice](licenses/GMR-LICENSE). These notices do not establish licensing for other robots.

## Training data and examples

The observation encoders and robot decoders use [BEDLAM](https://bedlam.is.tue.mpg.de/license.html) and [Human3.6M](https://vision.imar.ro/human3.6m/eula.php). The motion prior uses [HumanML3D](https://github.com/EricGuo5513/HumanML3D), which draws on [AMASS](https://amass.is.tue.mpg.de/license.html) and KIT-ML. Access to these datasets and their annotations requires separate permission under their respective terms. The example generator creates synthetic arrays locally. No training datasets, fitted sequences or text embedding caches are included.

For Human3.6M, please cite both publications specified in its agreement.

- C. Ionescu, D. Papava, V. Olaru and C. Sminchisescu. *Human3.6M: Large Scale Datasets and Predictive Methods for 3D Human Sensing in Natural Environments*. IEEE TPAMI, 2014.
- C. Ionescu, F. Li and C. Sminchisescu. *Latent Structured Models for Human Pose Estimation*. ICCV, 2011.

The overview and architecture illustrations and any third-party source imagery have separate rights. Availability here does not grant permission to reuse them.
