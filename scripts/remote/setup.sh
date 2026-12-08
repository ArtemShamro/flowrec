#!/usr/bin/env bash
# Bootstrap Linux x86_64/aarch64 without sudo. Requires Python 3.11 + venv.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"
"$PYTHON_BIN" -c 'import sys; assert sys.version_info[:2] == (3, 11), "Use Python 3.11"'
if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
    "$PYTHON_BIN" -m venv "$ROOT/.venv"
fi
"$ROOT/.venv/bin/python" -c 'import sys; assert sys.version_info[:2] == (3, 11), "Existing .venv must use Python 3.11"'
"$ROOT/.venv/bin/python" -m pip install -r "$ROOT/requirements.txt" comet_ml
"$ROOT/.venv/bin/python" -m pip check
if ! command -v rclone >/dev/null && [[ ! -x "$HOME/.local/bin/rclone" ]]; then
    "$ROOT/.venv/bin/python" - <<'PY'
import hashlib
import io
import os
import platform
from pathlib import Path
import urllib.request
import zipfile

if platform.system() != "Linux":
    raise SystemExit("Install rclone manually on non-Linux systems: https://rclone.org/install/")
arch = {"x86_64": "amd64", "aarch64": "arm64"}.get(platform.machine())
if arch is None:
    raise SystemExit("Unsupported architecture; install rclone manually.")
version = urllib.request.urlopen("https://downloads.rclone.org/version.txt", timeout=60).read().decode().strip().split()[-1]
filename = f"rclone-{version}-linux-{arch}.zip"
base = f"https://downloads.rclone.org/{version}/"
checksums = urllib.request.urlopen(base + "SHA256SUMS", timeout=60).read().decode()
expected = next(line.split()[0] for line in checksums.splitlines() if line.split()[-1].lstrip("*") == filename)
blob = urllib.request.urlopen(base + filename, timeout=120).read()
if hashlib.sha256(blob).hexdigest() != expected:
    raise SystemExit("rclone checksum mismatch")
with zipfile.ZipFile(io.BytesIO(blob)) as archive:
    binary = archive.read(f"rclone-{version}-linux-{arch}/rclone")
target = Path.home() / ".local/bin/rclone"
target.parent.mkdir(parents=True, exist_ok=True)
temporary = target.with_suffix(".tmp")
temporary.write_bytes(binary)
temporary.chmod(0o755)
os.replace(temporary, target)
print(f"Installed {version}: {target}")
PY
fi
mkdir -p "$ROOT/artifacts/remote_setup"
"$ROOT/.venv/bin/python" -m pip freeze > "$ROOT/artifacts/remote_setup/pip-freeze.txt"
"$ROOT/.venv/bin/python" - <<'PY'
import comet_ml
import torch
print(f"PyTorch: {torch.__version__}; CUDA available: {torch.cuda.is_available()}")
print("Comet SDK imported successfully")
PY
printf '%s\n' 'Ready. Activate .venv; add $HOME/.local/bin to PATH; run rclone config and comet login.'
