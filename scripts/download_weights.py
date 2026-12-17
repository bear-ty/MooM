"""Install verified MooM weights from Google Drive or a previously downloaded ZIP."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "checkpoints"
FILE_ID = "1X41SiOWQpDSW9X1YHYYbwrbJr8-AQuk3"
FOLDER = "https://drive.google.com/drive/folders/1bEjdmtYeigti9zDaqmj64S9cztS1mApG?usp=drive_link"
ARCHIVE_SHA256 = "1534c2b6767cd341c0ad4a9c8567e80d0ca3c4919a04419af321133493e5f091"
WEIGHTS = {"moom_codec.safetensors", "moom_prior.safetensors"}
NOTICES = {"GEM-LICENSE", "GEM-ATTRIBUTIONS.md", "NOTICE.txt"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(path):
    import gdown

    print("Downloading MooM-weights.zip from Google Drive...", flush=True)
    try:
        result = gdown.download(
            id=FILE_ID, output=str(path), use_cookies=False, timeout=(15, 90), retries=1
        )
        if not result or not path.is_file():
            raise OSError("No file returned")
    except Exception as error:
        raise RuntimeError(
            f"Google Drive download failed: {error}\n"
            f"Download MooM-weights.zip manually from {FOLDER}\n"
            "Then run MOOM_WEIGHTS_ZIP=/path/to/MooM-weights.zip bash scripts/setup_environment.sh"
        ) from error


def install(archive=None, target=CHECKPOINTS):
    manifest = (CHECKPOINTS / "SHA256SUMS.txt").read_text(encoding="utf8")
    expected = {name: digest for digest, name in (s.split() for s in manifest.splitlines())}
    if expected.keys() != WEIGHTS:
        raise ValueError("Unexpected repository checkpoint manifest")
    target.mkdir(parents=True, exist_ok=True)
    if archive is None and all(
        (target / name).is_file() and sha256(target / name) == digest
        for name, digest in expected.items()
    ):
        print("Both installed checkpoints passed SHA-256. Skipping download.")
        return

    required = (260 if archive else 500) * 2**20
    if shutil.disk_usage(target).free < required:
        raise OSError(f"Free at least {required // 2**20} MiB on the checkpoint volume and retry.")
    with tempfile.TemporaryDirectory(dir=target) as tmp:
        staging = Path(tmp)
        if archive is None:
            archive = staging / "MooM-weights.zip"
            fetch(archive)
        if sha256(archive) != ARCHIVE_SHA256:
            raise ValueError("MooM-weights.zip SHA-256 mismatch. Check the release and download again.")
        # Only stage known members. Keep the source repository's own checksum manifest.
        with zipfile.ZipFile(archive) as bundle:
            for name in sorted(WEIGHTS | NOTICES):
                with bundle.open("checkpoints/" + name) as src, (staging / name).open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        for name, digest in expected.items():
            if sha256(staging / name) != digest:
                raise ValueError(f"Checkpoint SHA-256 mismatch: {name}")
        for name in sorted(WEIGHTS | NOTICES):
            (staging / name).replace(target / name)
    print("Archive and both checkpoints passed SHA-256.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Local MooM-weights.zip, bypass Google Drive")
    args = parser.parse_args()
    try:
        install(args.archive)
    except (OSError, ValueError, RuntimeError, zipfile.BadZipFile, KeyError) as error:
        parser.exit(1, f"Weight setup failed: {error}\n")
