#!/usr/bin/env bash
# Linux, Python 3.10. Python packages go into the project's private .venv.
set -euo pipefail
unset PYTHONPATH PYTHONHOME
export PYTHONNOUSERSITE=1 PIP_DISABLE_PIP_VERSION_CHECK=1
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
py="$root/.venv/bin/python"
video=0
smpl="${SMPL_MODEL:-}"
while (( $# )); do
  case "$1" in
    --video) video=1 ;;
    --smpl)
      [[ $# -ge 2 && -n "$2" ]] || { echo "Expected --smpl /path/to/SMPL_NEUTRAL.pkl" >&2; exit 2; }
      smpl="$2"
      video=1
      shift ;;
    -h|--help)
      echo "Usage: bash scripts/setup_environment.sh [--video [--smpl /path/to/SMPL_NEUTRAL.pkl]]"
      exit 0 ;;
    *) echo "Unknown option: $1. Run with --help." >&2; exit 2 ;;
  esac
  shift
done
if (( video )); then
  if [[ -z "$smpl" ]]; then
    smpl="$root/local/SMPL_NEUTRAL.pkl"
    [[ -f "$smpl" ]] || smpl="$root/local/video/frontend/data/smpl/SMPL_NEUTRAL.pkl"
  fi
  if [[ ! -f "$smpl" || ! -s "$smpl" ]]; then
    echo "Pass --smpl /path/to/SMPL_NEUTRAL.pkl or place the licensed file in local/." >&2
    exit 2
  fi
  export SMPL_MODEL="$(realpath "$smpl")"
  if [[ -n "${MOOM_VIDEO_ASSETS:-}" ]]; then
    export MOOM_VIDEO_ASSETS="$(realpath "$MOOM_VIDEO_ASSETS")"
  fi
  for tool in g++ tar xz; do
    command -v "$tool" >/dev/null || { echo "Install $tool for MP4 setup." >&2; exit 2; }
  done
fi
archive="${MOOM_WEIGHTS_ZIP:-}"
if [[ -n "$archive" && "$archive" != /* ]]; then archive="$PWD/$archive"; fi
cd "$root"

if [[ ! -f .venv/pyvenv.cfg || ! -x "$py" ]]; then
  if [[ -e .venv || -L .venv ]]; then
    echo "Existing .venv is incomplete. Move it aside before setup." >&2
    exit 1
  fi
  python_bin="${PYTHON:-python3.10}"
  if ! "$python_bin" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 10))'; then
    echo "Install Python 3.10 with venv, or set PYTHON to a Python 3.10 executable." >&2
    exit 1
  fi
  "$python_bin" -m venv .venv
fi
"$py" - <<'PY'
import pathlib, sys
if (sys.version_info[:2] != (3, 10) or sys.prefix == sys.base_prefix
        or pathlib.Path(sys.prefix).resolve() != pathlib.Path(".venv").resolve()
        or "include-system-site-packages = false" not in pathlib.Path(".venv/pyvenv.cfg").read_text().lower()):
    sys.exit("Expected an isolated Python 3.10 .venv. Move the existing environment aside.")
PY

backend="${MOOM_TORCH:-auto}"
if [[ "$backend" == auto ]]; then
  backend=cpu
  if [[ -n "${CUDA_VISIBLE_DEVICES-yes}" ]] && command -v nvidia-smi >/dev/null &&
     [[ "$(nvidia-smi -L 2>/dev/null || true)" == *"GPU-"* ]]; then
    backend=cu124
  fi
fi
case "$backend" in
  cpu|cu124) ;;
  *) echo 'MOOM_TORCH must be auto, cpu or cu124.' >&2; exit 1 ;;
esac

echo "[1/3] Installing MooM dependencies for $backend"
pip_install=("$py" -m pip install --no-input)
# chumpy's source distribution imports pip and pkg_resources during setup.
"${pip_install[@]}" pip==24.3.1 setuptools==75.8.0 wheel==0.45.1
if [[ "$backend" == cpu ]]; then
  "${pip_install[@]}" --index-url https://download.pytorch.org/whl/cpu 'torch==2.5.1+cpu'
else
  # PyPI's Linux x86_64 torch 2.5.1 wheel includes the cu124 runtime dependencies.
  "${pip_install[@]}" 'torch==2.5.1,!=2.5.1+cpu'
fi
"${pip_install[@]}" --no-build-isolation -r requirements.txt
"$py" -m pip check
"$py" - "$backend" <<'PY'
import sys, torch
print("PyTorch", torch.__version__, "CUDA available:", torch.cuda.is_available())
if sys.argv[1] == "cu124" and (torch.version.cuda != "12.4" or not torch.cuda.is_available()):
    sys.exit("CUDA 12.4 is unavailable. Check the driver and visible GPUs, or use MOOM_TORCH=cpu.")
PY

echo "[2/3] Verifying MooM checkpoints"
if [[ -n "$archive" ]]; then
  "$py" scripts/download_weights.py --archive "$archive"
else
  "$py" scripts/download_weights.py
fi
unset MOOM_WEIGHTS
check=()
if (( video )); then
  unset MOOM_TRAM MOOM_VIDEO_PYTHON MOOM_DETECTOR MOOM_VIMO MOOM_VIDEO_PATH MOOM_MIDAS
  "$py" scripts/install_video.py --smpl "$SMPL_MODEL"
  check+=(--video)
fi
echo "[3/3] Testing inference"
"$py" scripts/doctor.py "${check[@]}"
"$py" -m unittest discover -s tests -v
echo "Ready. From the repository root run: source .venv/bin/activate"
