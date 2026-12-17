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
EXAMPLES = {
    "examples/squat_keys.npz": "40d4534acf467f26cf7ca0a6ac007db477bb344ce8b7d6d4fcac2c5ec4672d54",
    "examples/walk_prefix.npz": "c24c542c49f4e996675531f67d25d3b23c8800c77ef5d842f8cf21d047e373d4",
    "examples/wave_keys.npz": "cb7dfcfe36bf186270721b994d9e72bb2db64af0d2305bc79cc6e4b4ae2e28d1",
}
SKIP = {".git", ".venv", ".video-venv", "__pycache__", ".pytest_cache", "local", "outputs"}
SENSITIVE = re.compile(
    r"(?:/(?:home|data\d+)/[\w.-]+/|[a-z]:[\\/]Users[\\/]|(?:sk|hf)[_-][a-zA-Z0-9]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY)",
    re.I,
)


def inventory():
    size = 0
    remaining = EXAMPLES.copy()
    for p in ROOT.rglob("*"):
        parts = p.relative_to(ROOT).parts
        if SKIP.intersection(parts) or not p.is_file():
            continue
        example = remaining.pop(p.relative_to(ROOT).as_posix(), None)
        if p.is_symlink() or p.stat().st_size > 5_000_000:
            raise ValueError(f"Unexpected asset: {p.name}")
        if example:
            if hashlib.sha256(p.read_bytes()).hexdigest() != example:
                raise ValueError(f"Example hash mismatch: {p.name}")
        elif p.suffix.lower() in DISALLOWED:
            raise ValueError(f"Unexpected asset: {p.name}")
        elif p.suffix != ".webp" and SENSITIVE.search(p.read_text(encoding="utf8")):
            raise ValueError(f"Inspect local path or credential in {p.name}")
        size += p.stat().st_size
    if remaining:
        raise ValueError(f"Missing examples: {sorted(remaining)}")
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
