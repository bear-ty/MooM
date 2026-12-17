"""Exercise video setup without a GPU, network access or third-party model files."""
import hashlib
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from moom import mp4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import install_video
    import video_sources
finally:
    sys.path.pop(0)


class VideoSetup(unittest.TestCase):
    def test_managed_paths(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            root = Path(tmp)
            with patch.object(mp4, "ROOT", root):
                repo = root / "local/video/frontend"
                worker = root / ".video-venv/bin/python"
                for path in (worker, repo / "lib/models/hmr_vimo.py", repo / "assets/yolo/yolov8x.pt",
                             repo / "data/pretrain/vimo_checkpoint.pth.tar",
                             repo / "data/pretrain/camcalib_sa_biased_l2.ckpt"):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.touch()
                checkout, py, detector, vimo = mp4.settings()
                self.assertEqual(checkout, repo.resolve())
                self.assertEqual(py, str(worker))
                self.assertEqual(detector.name, "yolov8x.pt")
                self.assertEqual(vimo.name, "vimo_checkpoint.pth.tar")
                self.assertEqual(Path(mp4.video_env()["TORCH_HOME"]), root / "local/video/torch")
                self.assertNotIn("TORCH_HOME", os.environ)

    def test_external_environment(self):
        overrides = dict(MOOM_TRAM="project", MOOM_VIDEO_PYTHON="worker", TORCH_HOME="hub")
        with patch.dict(os.environ, overrides, clear=True):
            env = mp4.video_env()
            self.assertNotIn("TRAM_CAMERA_DEPS", env)
            self.assertTrue(overrides.items() <= env.items())

    def test_verify_and_reuse(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(install_video.requests, "get") as net:
            source, dest = Path(tmp) / "asset", Path(tmp) / "installed"
            sha = hashlib.sha256(b"model").hexdigest()
            source.write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                install_video.ensure(dest, "unused", sha, source)
            self.assertFalse(dest.exists())
            source.write_bytes(b"model")
            install_video.ensure(dest, "unused", sha, source)
            install_video.ensure(dest, "unused", sha)
            net.assert_not_called()
            self.assertEqual(dest.read_bytes(), b"model")

    def test_manifest(self):
        hashes = [item[-1] for item in (*video_sources.SOURCES.values(),
                                        *video_sources.TOOLKIT.values(),
                                        *video_sources.MODELS.values(), video_sources.ZOE)]
        hashes.extend(video_sources.TRAM_FILES.values())
        for sha in hashes:
            self.assertRegex(sha, "^[0-9a-f]{64}$")
