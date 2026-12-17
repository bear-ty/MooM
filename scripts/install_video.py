"""Install the MP4 worker from the core Python environment on Linux x86-64."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import gdown
import requests

from video_sources import (CUDA, DROID, FRONTEND, HUB, MODELS, SOURCES, TOOLKIT,
                           TRAM, TRAM_FILES, VIDEO, ZOE)

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".video-venv"
PY = VENV / "bin/python"  # Resolving the executable symlink would escape the venv.


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(2**20), b""):
            sha.update(block)
    return sha.hexdigest()


def ensure(target, url, sha, cached=None):
    """Verify each file before installing it, including locally supplied copies."""
    if target.is_file() and digest(target) == sha:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Preparing {target}", flush=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / target.name
        if cached and cached.is_file():
            shutil.copyfile(cached, staged)
        elif url.startswith("gdrive:"):
            gdown.download(id=url.split(":")[1], output=str(staged), use_cookies=False,
                           timeout=(20, 120), retries=2)
        else:
            with requests.get(url, stream=True, timeout=(20, 120)) as response:
                response.raise_for_status()
                with staged.open("wb") as out:
                    for chunk in response.iter_content(2**20):
                        out.write(chunk)
        if not staged.is_file() or digest(staged) != sha:
            raise ValueError(f"SHA-256 mismatch for {target}. Check {cached or url}")
        staged.replace(target)


def unpack(resources):
    for name, (destination, url, sha) in resources.items():
        marker = destination / f".moom-{name}"
        if marker.is_file() and marker.read_text() == sha:
            continue
        archive = VIDEO / "downloads" / (name + ".download")
        ensure(archive, url, sha)
        destination.mkdir(parents=True, exist_ok=True)
        # Only extract exact, SHA-256 pinned archives, never a user-supplied tree.
        subprocess.run(["tar", "--no-same-owner", "--strip-components=1", "-xf",
                        archive, "-C", destination], check=True)
        marker.write_text(sha)


def packages():
    if not VENV.exists():
        subprocess.run([sys.executable, "-m", "venv", VENV], check=True)
    cfg = VENV / "pyvenv.cfg"
    if (VENV.is_symlink() or not PY.is_file() or not cfg.is_file()
            or "include-system-site-packages = false" not in cfg.read_text().lower()):
        raise ValueError(f"Expected a private Python 3.10 environment at {VENV}")
    subprocess.run([PY, "-c", "import sys; assert sys.version_info[:2] == (3,10) and "
                    "sys.prefix == sys.argv[1] and sys.prefix != sys.base_prefix", VENV], check=True)
    pip = [PY, "-m", "pip", "install", "--no-input", "--quiet"]
    subprocess.run([*pip, "pip==24.3.1", "setuptools==75.8.0", "wheel==0.45.1"], check=True)
    subprocess.run([*pip, "numpy==1.23.5", "torch==2.3.0,!=2.3.0+cpu", "torchvision==0.18.0"],
                   check=True)
    subprocess.run([*pip, "--no-build-isolation", "-r", "requirements-video.txt"], check=True)
    subprocess.run([*pip, "--no-index", "--find-links", "https://data.pyg.org/whl/torch-2.3.0+cu121.html",
                    "--only-binary=:all:", "torch-scatter==2.1.2+pt23cu121"], check=True)
    legacy = VIDEO / "camera-timm"
    if not (legacy / "timm-0.6.13.dist-info/METADATA").is_file():
        subprocess.run([*pip, "--target", legacy, "--no-deps", "timm==0.6.13"], check=True)
    subprocess.run([PY, "-m", "pip", "check"], check=True)


def compile_camera():
    arch = subprocess.check_output([PY, "-c", """
import torch
if not torch.cuda.is_available() or torch.version.cuda != '12.1':
    raise SystemExit("The MP4 worker needs a CUDA GPU and PyTorch 2.3.0+cu121.")
print('%d%d' % torch.cuda.get_device_capability())
"""], text=True).strip()
    lie = DROID / "lietorch"
    stamp = lie / ".moom-built"
    version = f"{arch} {SOURCES['frontend'][2]} {SOURCES['lietorch'][2]} {SOURCES['eigen'][2]}"
    if (stamp.is_file() and stamp.read_text() == version
            and all(any(lie.glob(name + ".*.so")) for name in ("droid_backends", "lietorch_backends"))):
        return

    # Use a private toolkit matched to the worker wheel, independent of /usr/local/cuda.
    unpack(TOOLKIT)
    nv = VENV / "lib/python3.10/site-packages/nvidia"
    for folder in sorted(nv.glob("*/include")):
        shutil.copytree(folder, CUDA / "include", dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("__pycache__", "*.py"))
    runtime = (nv / "cuda_runtime/lib/libcudart.so.12").resolve(strict=True)
    link = CUDA / "lib64/libcudart.so"
    link.parent.mkdir(exist_ok=True)
    if link.is_symlink():
        link.unlink()
    link.symlink_to(runtime)
    env = dict(os.environ, CUDA_HOME=str(CUDA.resolve()), TRAM_CUDA_ARCH=arch,
               MAX_JOBS=os.getenv("MAX_JOBS", "2"), CFLAGS="-g0", CXXFLAGS="-g0",
               PATH=f"{VENV}/bin:{CUDA.resolve()}/bin:{os.environ['PATH']}")
    print(f"Building DROID and LieTorch for sm_{arch}", flush=True)
    subprocess.run([PY, "scripts/build_droid_extensions.py", "build_ext", "--inplace"],
                   cwd=FRONTEND, env=env, check=True)
    stamp.write_text(version)


def models(smpl):
    assets = os.getenv("MOOM_VIDEO_ASSETS")
    for path, sha in TRAM_FILES.items():
        ensure(FRONTEND / path, TRAM + path, sha, Path(assets) / path if assets else None)
    for path, (url, sha) in MODELS.items():
        ensure(FRONTEND / path, url, sha, Path(assets) / path if assets else None)
    ensure(HUB / "checkpoints/ZoeD_M12_N.pt", *ZOE,
           Path(assets) / "ZoeD_M12_N.pt" if assets else None)
    link = FRONTEND / "data/smpl/SMPL_NEUTRAL.pkl"
    if link.resolve() != smpl:
        if link.is_symlink():
            link.unlink()
        if link.exists():
            raise ValueError(f"Move your existing {link} before changing the model.")
        link.symlink_to(smpl)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smpl", type=Path, required=True)
    smpl = parser.parse_args().smpl.expanduser().resolve(strict=True)
    os.chdir(ROOT)
    if not smpl.is_file() or not smpl.stat().st_size:
        raise ValueError("Pass --smpl /path/to/SMPL_NEUTRAL.pkl")
    print("Installing the MP4 dependencies", flush=True)
    packages()
    unpack(SOURCES)
    compile_camera()
    models(smpl)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, requests.RequestException, subprocess.CalledProcessError) as exc:
        sys.exit(f"Video setup failed. {exc}\nSee docs/VIDEO_FRONTEND.md and rerun setup to resume.")
