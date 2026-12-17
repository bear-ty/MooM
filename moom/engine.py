"""The public inference surface. One sample, shared across all requested robots."""

import hashlib
import os
import sys
from .contact import refine
from .output_filter import polish
from .timeline import constrain, check_world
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
        r"(?:(?:a |the )?(?:person |man |woman )?)?(?:is )?(?:keep walking|continue walking|walk|walking|walks) (?:straight )?(?:forward|forwards|ahead)(?: continuously)?", text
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


def default_body_model():
    if os.getenv("SMPL_MODEL"):
        return os.environ["SMPL_MODEL"]
    local = Path(__file__).resolve().parents[1] / "local"
    for path in (local / "video/frontend/data/smpl/SMPL_NEUTRAL.pkl", local / "SMPL_NEUTRAL.pkl"):
        if path.is_file():
            return str(path)
    return None


class MooM:
    """Keep the codec on CPU. Only diffusion uses the selected accelerator."""

    def __init__(self, weights=None, device="cpu", smpl=None, t5="google-t5/t5-3b"):
        root = Path(__file__).resolve().parents[1]
        self.directory = Path(weights) if weights is not None else root / "checkpoints"
        self.device = torch.device(device)
        self.smpl_path = smpl or default_body_model()
        self.t5 = t5
        self._body = self._prior = self._text = None
        self.codec = Codec(self._read("moom_codec.safetensors"))
        self.info = {}
        self._motion = None
        self._soles = None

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

            if (os.path.isabs(str(self.t5)) or str(self.t5).startswith(".")) and not Path(self.t5).is_dir():
                raise ValueError("Missing T5 directory. Set --t5-path to the complete T5-3B folder or provide --embedding.")
            print("Loading T5-3B from", self.t5, file=sys.stderr)
            if not Path(self.t5).is_dir():
                from huggingface_hub.constants import HF_HUB_CACHE
                print("First download approx. 11.4 GB. Cache",HF_HUB_CACHE,file=sys.stderr)
            self._text = (
                T5Tokenizer.from_pretrained(self.t5, legacy=True, clean_up_tokenization_spaces=True),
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
        shared = self.body.encode(self.codec.smpl, pose, beta, trans)
        from .body import human_sole_points
        model = self.body.model
        b = np.broadcast_to(np.asarray(beta, 'f'), (len(pose),10)).copy()
        pose = np.asarray(pose,'f')
        pose = np.pad(pose, ((0,0),(0,72-pose.shape[1])))
        soles = human_sole_points(pose, b, np.asarray(trans,'f'), model)
        floor = np.quantile(soles[...,2].min((1,2)), .10)
        soles[...,2] -= floor
        height = float(np.ptp(model.v_template.numpy()[:,1]+model.shapedirs.numpy()[:,1] @ np.median(b,0)))
        self.info.update(human_height_m=height, reference_z_m=float(floor))
        return self._remember(shared, soles/height)

    def _remember(self, shared, soles=None):
        self._motion_info = self.info
        self._motion = shared
        self._soles = soles
        return shared

    def from_video(self, file, **kwargs):
        from .mp4 import read_clip
        return read_clip(self, file, **kwargs)

    @torch.no_grad()
    def keyposes(self, pose, beta):
        return self.body.encode(self.codec.smpl, pose, beta, independent=True)

    @torch.no_grad()
    def from_video_features(
        self, root_trans, root_rot_quat, *, u=None, v=None, condition=None, z=None
    ):
        if hasattr(self, "video_arrays"):
            del self.video_arrays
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
        check_world(p, q)
        from .geometry import quaternion_matrix, heading
        q0 = torch.as_tensor(q[:1] / np.linalg.norm(q[0]), dtype=torch.float64)
        self.info = {"source":"video","input_origin_m":p[0].tolist(),
                     "input_heading_rad":float(heading(quaternion_matrix(q0))[0]),
                     "zero_features":bool(not np.any(z))}
        if not np.any(z) and not np.any(p):
            raise ValueError("Empty features and root. Provide a tracked person and a valid world root.")
        shared = filtered_rgb_prefix(z, p, q, self.codec.decoder.heads["g1"], metadata=self.info).numpy()
        check = decode(shared, self.codec, 'g1')
        check_world(check['root_trans'],check['root_rot_quat'])
        return self._remember(shared)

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
        hard_anchors=False,
        indices=None,
        poses=None,
        prompt=None,
        embedding=None,
        seed=None,
    ):
        kind = activity(prompt)
        duration_source = "auto" if frames is None else "explicit"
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
        meta_features = features
        features, constraints = constrain(features, known, idx, p, g1, hard_anchors)
        self._anchors = None
        if idx.size:
            goal = g1(known[idx])['dof']
            summary = {}
            for step, sample in (('sample',cut), ('smooth',meta_features), ('constrained',features)):
                qm = g1(sample)['dof'][idx]
                summary[step] = np.mean(abs(qm-goal),axis=1).tolist()
            self._anchors = known[idx].copy()
            constraints['g1_dof_mae_rad'] = summary
        self.info = dict(
            source="generation", kind=kind, duration_source=duration_source,
            hard_anchors=bool(hard_anchors), constraints=constraints,
            seed=seed,
            start=int(start),
            extra_frames=int(margin),
            anchors=idx.tolist(),
            **meta,
        )
        return self._remember(features)

    @torch.no_grad()
    def decode(self, shared, robots="g1", *, history=None):
        """Apply the eight calibrated heads and enforce the published joint ranges."""
        if not len(shared):
            raise ValueError("Empty motion")
        features = tensor(shared, len(shared), 266)
        tracks = {}
        same = shared is self._motion
        info = self._motion_info if same else {"source":"shared"}
        limits, contacts = {}, {}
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
            track, diag = refine(track, name, human=self._soles if same else None,
                                 prefix=info.get("prefix",0), anchors=info.get("anchors",()),
                                 kind=info.get("kind","free"), protect=info.get("hard_anchors",False), observed=info["source"]=="video")
            if info["source"] == "video":
                check_world(track["root_trans"] * LAYOUT["g1"]["height"]/spec["height"], track["root_rot_quat"])
            if not np.isfinite(track['dof']).all() or not np.isfinite(track['root_trans']).all():
                raise FloatingPointError(f"Invalid support correction for {name}")
            pivot = info.get('prefix',0)
            if pivot:
                diag['join_rad'] = float(abs(track['dof'][pivot]-track['dof'][pivot-1]).max())
            contacts[name] = diag
            tracks[name] = track
        if history is not None and info.get('prefix'):
            from .archive import restore
            restore(history,tracks,shared,info['prefix'])
        end_filter = {}
        for name in tracks:
            tracks[name], end_filter[name] = polish(tracks[name], name, info)
            if info.get('anchors') and getattr(self, '_anchors',None) is not None:
                ids = np.asarray(info['anchors'])
                target = decode(self._anchors, self.codec, name)
                qerr = abs(tracks[name]['dof'][ids] - target['dof'])
                zerr = abs(tracks[name]['root_trans'][ids,2] - target['root_trans'][:,2])
                row,joint = np.unravel_index(np.argmax(qerr),qerr.shape)
                contacts[name]['anchor_errors'] = dict(dof_mae_rad=qerr.mean(1).tolist(),
                    z_m=zerr.tolist(),max_dof_rad=float(qerr[row,joint]),
                    frame=int(ids[row]),joint=LAYOUT[name]['joints'][joint])
            if info["source"] == "video":
                check_world(tracks[name]['root_trans'] * LAYOUT['g1']['height']/LAYOUT[name]['height'],
                            tracks[name]['root_rot_quat'])
        self.info = dict(info, limits=limits, contacts=contacts, output_filter=end_filter)
        return tracks
