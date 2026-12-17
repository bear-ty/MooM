"""Run from the repository root with python -m unittest discover -s tests."""

import importlib.util
import os
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from examples.inputs import create
from moom import MooM, LAYOUT
from moom.engine import activity, robot_ids
from moom.frontend import local_condition
from moom.geometry import decode
from moom.refinement import soften, rhythm_map


class Contracts(unittest.TestCase):
    def test_types(self):
        self.assertEqual(activity("keep walking forward"), "walk")
        self.assertEqual(activity("a person is doing jumping jacks"), "jacks")
        self.assertEqual(len(robot_ids("all")), 8)
        self.assertEqual(robot_ids(["G1", "H1", "G1"]), ["g1", "h1_with_hand_without_hand"])
        self.assertEqual(
            [len(v["joints"]) for v in LAYOUT.values()], [29, 26, 32, 29, 21, 23, 20, 30]
        )
        for cfg in LAYOUT.values():
            self.assertEqual(len(cfg["joints"]), len(set(cfg["joints"])))
            self.assertTrue(np.all(np.array(cfg["upper"]) >= cfg["lower"]))

    def test_local_rotations(self):
        x = torch.tensor([1.0, 0, 0, 0, 1, 0]).repeat(1, 16, 24)
        y = local_condition(x, torch.zeros(1, 16, 10))
        self.assertEqual(tuple(y.shape), (1, 16, 148))
        self.assertTrue(torch.equal(y[..., :138], x[..., 6:]))

    def test_preservation(self):
        data = np.random.default_rng(13).normal(size=(60, 266)).astype("f")
        ids = [19, 28, 42, 59]
        out = soften(data, ids, 15)
        np.testing.assert_array_equal(data[:15], out[:15])
        np.testing.assert_array_equal(data[ids], out[ids])
        np.testing.assert_array_equal(data[:, [256, 257, 259]], out[:, [256, 257, 259]])
        self.assertTrue(np.any(data != out))
        grid = rhythm_map(150, np.array([10, 30, 68, 90, 130]), "jacks")
        self.assertEqual((grid[0], grid[-1]), (0, 149))
        self.assertLessEqual(abs(np.diff(grid) - 1).max(), 0.25001)


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = Path(os.getenv("MOOM_WEIGHTS", ROOT / "checkpoints"))


@unittest.skipUnless((WEIGHTS / "moom_codec.safetensors").exists(), "Extract checkpoints first")
class EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.engine = MooM(WEIGHTS, smpl=os.getenv("SMPL_MODEL"))
        cls.tmp = tempfile.TemporaryDirectory()
        cls.folder = Path(cls.tmp.name)
        create(cls.folder)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def check(self, shared):
        e = self.engine
        tracks = e.decode(shared, "all")
        self.assertEqual(set(tracks), set(LAYOUT))
        for name, t in tracks.items():
            ref = decode(shared, e.codec, name)
            spec = LAYOUT[name]
            self.assertEqual(t["fps"], 30)
            self.assertEqual(t["dof"].shape, (len(shared), len(spec["joints"])))
            self.assertTrue(np.isfinite(t["dof"]).all())
            np.testing.assert_allclose(
                np.linalg.norm(t["root_rot_quat"], axis=-1), 1, atol=1e-5
            )
            self.assertIn(name, e.info["contacts"])
            self.assertIn(name, e.info["output_filter"])
            self.assertTrue((t["dof"] >= np.array(spec["lower"])-1.e-6).all())
            self.assertTrue((t["dof"] <= np.array(spec["upper"])+1.e-6).all())
            # Refinement can shift heights. The symmetric finish must only make
            # small lateral edits, with no time shift and no endpoint drift.
            np.testing.assert_allclose(t["root_trans"][:,:2],ref["root_trans"][:,:2],atol=.0041)
            np.testing.assert_array_equal(t["root_trans"][[0,-1],:2],ref["root_trans"][[0,-1],:2])
            baseline = np.clip(ref["dof"],spec["lower"],spec["upper"])
            self.assertLessEqual(float(abs(t["dof"]-baseline).max()), .18)
        self.assertTrue(set(("lib", "gem", "scripts")).isdisjoint(__import__("sys").modules))

    def test_video(self):
        with np.load(self.folder / "features.npz") as x:
            self.check(self.engine.from_video_features(**{k: x[k] for k in x if k != "fps"}))

    @unittest.skipUnless(os.getenv("SMPL_MODEL"), "Set SMPL_MODEL to test licensed body inputs")
    def test_body(self):
        with np.load(self.folder / "body.npz") as x:
            self.check(self.engine.from_smpl(x["pose"], x["beta"], x["trans"]))
        with np.load(self.folder / "anchors.npz") as x:
            poses = self.engine.keyposes(x["pose"], x["beta"])
            self.check(self.engine.from_keyframes(x["indices"], poses, frames=90, seed=17))

    def test_generation(self):
        e = self.engine
        tokens = np.random.default_rng(41).normal(size=(50, 1024)).astype("f")
        tokens[9:] = 0
        x = e.from_text(embedding=tokens, frames=45, seed=12)
        self.check(x)
        y = e.from_keyframes([0, 44], x[[0, 44]], frames=45, seed=73)
        self.check(y)
        z = e.compose(
            prefix=x[:10],
            indices=[12, 20, 25, 35, 44],
            poses=x[[12, 20, 25, 35, 44]],
            frames=45,
            seed=23,
            embedding=tokens,
        )
        np.testing.assert_array_equal(z[:10], x[:10])
        self.check(z)
        with self.assertRaises(ValueError):
            e.compose(prefix=x[:10], indices=[9], poses=x[[9]], frames=45)
