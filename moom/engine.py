"""The public inference surface. One sample, shared across all requested robots."""

import hashlib
from pathlib import Path
import re
import secrets
import numpy as np
import torch
from safetensors.torch import load_file

from .codec import Codec, LAYOUT
from .geometry import decode
from .video import filtered_rgb_prefix
from .prior import Prior
from .refinement import recommend, finish, active_crop


def activity(prompt):
    text = " ".join(re.findall("[a-z]+", (prompt or "").lower()))
    if re.fullmatch(
        r"(?:keep walking|continue walking|walk|walking|walks) (?:straight )?forward", text
    ):
        return "walk"
    if re.fullmatch(
        r"(?:(?:a |the )?(?:person |man |woman )?)?(?:is )?(?:(?:doing|performs|does|do|perform) )?jumping jacks(?: continuously)?",
        text,
    ):
        return "jacks"
    if "wave" in text and "right" in text:
        return "wave"
    if "throw" in text and "right" in text:
        return "throw"
    return "free"


def robot_ids(robots):
    if isinstance(robots, str):
        robots = robots.split(",")
    lookup = {key.lower(): k for k, v in LAYOUT.items() for key in (k, v["name"])}
    if not robots:
        raise ValueError("Select at least one robot")
    if len(robots) == 1 and robots[0].lower() == "all":
        return list(LAYOUT)
    try:
        return list(dict.fromkeys(lookup[name.strip().lower()] for name in robots))
    except KeyError as exc:
        raise ValueError(f"Unknown robot {exc}. See the robot table in README.") from exc


def tensor(value, n, width):
    x = torch.as_tensor(value, dtype=torch.float32)
    if x.shape != (n, width) or not torch.isfinite(x).all():
        raise ValueError(
            f"Expected finite data with shape ({n}, {width}), got {tuple(x.shape)}"
        )
    return x


class MooM:
    """Keep the codec on CPU. Only diffusion uses the selected accelerator."""

    def __init__(self, weights=None, device="cpu", smpl=None, t5="google-t5/t5-3b"):
        root = Path(__file__).resolve().parents[1]
        self.directory = Path(weights) if weights is not None else root / "checkpoints"
        self.device = torch.device(device)
        self.smpl_path = smpl
        self.t5 = t5
        self._body = self._prior = self._text = None
        self.codec = Codec(self._read("moom_codec.safetensors"))
        self.info = {}

    def _read(self, name):
        manifest = Path(__file__).resolve().parents[1] / "checkpoints" / "SHA256SUMS.txt"
        hashes = {
            fn: h for h, fn in (line.split() for line in manifest.read_text().splitlines())
        }
        path = self.directory / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Extract the MooM weights archive first.")
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != hashes[name]:
            raise ValueError(f"Checksum mismatch for {name}")
        return load_file(str(path))

    @property
    def body(self):
        if self._body is None:
            from .body import BodyInput

            if not self.smpl_path:
                raise ValueError("Supply the licensed SMPL_NEUTRAL.pkl for body pose inputs")
            self._body = BodyInput(self.smpl_path)
        return self._body

    @property
    def prior(self):
        if self._prior is None:
            self._prior = Prior(self._read("moom_prior.safetensors"), self.device)
        return self._prior

    @torch.no_grad()
    def embed(self, prompt):
        if not prompt or not prompt.strip():
            raise ValueError("Text must be nonempty")
        if self._text is None:
            from transformers import T5EncoderModel, T5Tokenizer

            self._text = (
                T5Tokenizer.from_pretrained(self.t5),
                T5EncoderModel.from_pretrained(self.t5).eval(),
            )
        tokenizer, encoder = self._text
        batch = tokenizer(
            [prompt], return_tensors="pt", padding="max_length", max_length=50, truncation=True
        )
        hidden = encoder(
            input_ids=batch.input_ids, attention_mask=batch.attention_mask
        ).last_hidden_state
        return (hidden * batch.attention_mask.unsqueeze(-1))[0].float().numpy()

    @torch.no_grad()
    def from_smpl(self, pose, beta, trans):
        self.info = {"source": "smpl"}
        return self.body.encode(self.codec.smpl, pose, beta, trans)

    @torch.no_grad()
    def keyposes(self, pose, beta):
        return self.body.encode(self.codec.smpl, pose, beta, independent=True)

    @torch.no_grad()
    def from_video_features(
        self, root_trans, root_rot_quat, *, u=None, v=None, condition=None, z=None
    ):
        n = len(root_trans)
        if n < 1:
            raise ValueError("Video cannot be empty")
        if z is None:
            z = self.codec.rgb(
                tensor(u, n, 1024)[None],
                tensor(v, n, 384)[None],
                tensor(condition, n, 148)[None],
            )[0].numpy()
        else:
            if any(a is not None for a in (u, v, condition)):
                raise ValueError("Supply either z or u, v, condition")
            z = tensor(z, n, 256).numpy()
        p = tensor(root_trans, n, 3).numpy()
        q = tensor(root_rot_quat, n, 4).numpy()
        if np.any(np.linalg.norm(q, axis=1) < 1e-6):
            raise ValueError("Invalid root quaternion")
        self.info = {"source": "video"}
        return filtered_rgb_prefix(z, p, q, self.codec.decoder.heads["g1"]).numpy()

    def from_text(self, prompt=None, *, frames=None, embedding=None, seed=None):
        if not prompt and embedding is None:
            raise ValueError("Supply text or its precomputed embedding")
        return self.compose(prompt=prompt, frames=frames, embedding=embedding, seed=seed)

    def from_keyframes(self, indices, poses, *, frames, **kwargs):
        return self.compose(indices=indices, poses=poses, frames=frames, **kwargs)

    @torch.no_grad()
    def compose(
        self,
        *,
        frames=None,
        prefix=None,
        indices=None,
        poses=None,
        prompt=None,
        embedding=None,
        seed=None,
    ):
        kind = activity(prompt)
        if frames is None:
            if prefix is not None or indices is not None:
                raise ValueError("Specify total frames when using a prefix or poses")
            frames = recommend(kind)
        if not isinstance(frames, (int, np.integer)) or not 30 <= frames <= 300:
            raise ValueError("Use 30 to 300 frames, including the prefix")
        if prompt is not None and not prompt.strip():
            raise ValueError("Text must be nonempty")
        idx = np.asarray([] if indices is None else indices)
        if idx.ndim != 1 or (idx.size and idx.dtype.kind not in "iu"):
            raise ValueError("Expected integer frame indices")
        idx = idx.astype(int)
        p = 0 if prefix is None else len(prefix)
        if (
            p > frames - 3
            or np.any(idx < p)
            or np.any(idx >= frames)
            or np.any(np.diff(idx) <= 0)
        ):
            raise ValueError("Check prefix length, index order and keyframe overlap")
        if bool(idx.size) != (poses is not None):
            raise ValueError("Provide both keyframe indices and their poses")
        if not (p or idx.size or prompt or embedding is not None):
            raise ValueError("Missing motion or text condition")
        if idx.size:
            kind = "free"
        margin = min(105, 300 - frames) if kind == "walk" else 0
        known = np.zeros((frames + margin, 266), np.float32)
        mask = np.zeros((len(known), 3), bool)
        if p:
            known[:p] = tensor(prefix, p, 266).numpy()
            mask[:p] = True
        if idx.size:
            known[idx] = tensor(poses, len(idx), 266).numpy()
            mask[idx, :2] = True
        if embedding is None:
            embedding = self.embed(prompt) if prompt else np.zeros((50, 1024), np.float32)
        tokens = tensor(embedding, 50, 1024).numpy()
        seed = secrets.randbits(31) if seed is None else int(seed)
        raw = self.prior.sample(tokens, known, mask, seed)

        def g1(x):
            return decode(x, self.codec, "g1")

        start = active_crop(raw, frames, g1) if margin and not p else 0
        cut = raw[start : start + frames].copy()
        cut[0, [256, 257, 259]] = 0
        features, meta = finish(cut, known[:frames], idx, p, kind, g1)
        self.info = dict(
            source="generation",
            seed=seed,
            start=int(start),
            extra_frames=int(margin),
            anchors=idx.tolist(),
            **meta,
        )
        return features

    @torch.no_grad()
    def decode(self, shared, robots="g1"):
        """Apply the eight calibrated heads and enforce the published joint ranges."""
        if not len(shared):
            raise ValueError("Empty motion")
        features = tensor(shared, len(shared), 266)
        tracks = {}
        limits = {}
        for name in robot_ids(robots):
            track = decode(features, self.codec, name)
            if not all(
                np.isfinite(track[k]).all() for k in ("dof", "root_trans", "root_rot_quat")
            ):
                raise FloatingPointError(f"Nonfinite trajectory for {name}")
            raw = track["dof"]
            spec = LAYOUT[name]
            q = np.clip(
                raw, np.asarray(spec["lower"], dtype="f"), np.asarray(spec["upper"], dtype="f")
            )
            track["dof"] = q
            limits[name] = {
                "adjusted_values": int(np.count_nonzero(q != raw)),
                "max_adjustment_rad": float(np.max(np.abs(raw - q))),
            }
            tracks[name] = track
        self.info["limits"] = limits
        return tracks
