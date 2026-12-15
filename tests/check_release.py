"""Local inventory check for a source distribution and its separate weights."""

from pathlib import Path
import argparse
import hashlib
import json
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DISALLOWED = {
    ".pkl",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".safetensors",
    ".bin",
    ".obj",
    ".stl",
    ".urdf",
    ".mp4",
    ".zip",
    ".npz",
    ".npy",
    ".env",
}
SKIP = {".git", ".venv", "__pycache__", ".pytest_cache", "local", "outputs"}
SENSITIVE = re.compile(
    r"(?:/(?:home|data\d+)/[\w.-]+/|[a-z]:[\\/]Users[\\/]|(?:sk|hf)[_-][a-zA-Z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY)",
    re.I,
)


def inventory():
    size = 0
    for p in ROOT.rglob("*"):
        parts = p.relative_to(ROOT).parts
        if SKIP.intersection(parts) or not p.is_file():
            continue
        if p.is_symlink() or p.suffix.lower() in DISALLOWED or p.stat().st_size > 5_000_000:
            raise ValueError(f"Unexpected asset: {p.name}")
        if p.suffix != ".webp" and SENSITIVE.search(p.read_text(encoding="utf8")):
            raise ValueError(f"Inspect local path or credential in {p.name}")
        size += p.stat().st_size
    if size > 15_000_000:
        raise ValueError("Check source archive size")
    print("Source inventory passed", size, "bytes")


def check_archive(path):
    manifest = ROOT / "checkpoints/SHA256SUMS.txt"
    expected = {k: v for v, k in (line.split() for line in manifest.read_text().splitlines())}
    with zipfile.ZipFile(path) as z:
        names = set(expected) | {
            "SHA256SUMS.txt",
            "NOTICE.txt",
            "GEM-LICENSE",
            "GEM-ATTRIBUTIONS.md",
        }
        if len(z.namelist()) != len(names) or set(z.namelist()) != {
            "checkpoints/" + k for k in names
        }:
            raise ValueError("Unexpected archive members")
        if (
            z.read("checkpoints/SHA256SUMS.txt").decode().splitlines()
            != manifest.read_text().splitlines()
        ):
            raise ValueError("Mismatching manifests")
        for name, digest in expected.items():
            with z.open("checkpoints/" + name) as f:
                count = f.read(8)
                length = int.from_bytes(count, "little")
                if not 0 < length < 1_000_000:
                    raise ValueError("Invalid tensor header length")
                header = f.read(length)
                tensors = json.loads(header)
                if SENSITIVE.search(header.decode()) or "__metadata__" in tensors:
                    raise ValueError("Unexpected metadata")
                h = hashlib.sha256(count + header)
                for block in iter(lambda: f.read(1 << 20), b""):
                    h.update(block)
                if h.hexdigest() != digest:
                    raise ValueError(f"Hash mismatch for {name}")
                print(name, len(tensors), "tensors verified")
        if z.testzip() is not None:
            raise ValueError("Archive integrity check failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    inventory()
    if args.archive:
        check_archive(args.archive)
