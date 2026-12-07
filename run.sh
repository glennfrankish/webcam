#!/usr/bin/env bash
# Launch the EMEET webcam test app with a local virtualenv.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# pip extracts wheels into TMPDIR; keep it on /home (not tiny root /tmp)
export TMPDIR="${TMPDIR:-$ROOT/.tmp}"
mkdir -p "$TMPDIR"

log() { printf 'run.sh: %s\n' "$*" >&2; }
die() { log "ERROR: $*"; exit 1; }

ensure_venv() {
  local py="$ROOT/.venv/bin/python"
  local pip="$ROOT/.venv/bin/pip"

  if [[ ! -x "$py" ]]; then
    log "Creating virtualenv at $ROOT/.venv ..."
    command -v python3 >/dev/null 2>&1 || die "python3 not found on PATH"
    python3 -m venv "$ROOT/.venv" || die "python3 -m venv failed (disk full? try: df -h / /home)"
    [[ -x "$py" ]] || die ".venv/bin/python missing after venv create"
    log "Virtualenv created."
  else
    log "Using existing virtualenv: $py"
  fi

  log "Installing/updating Python dependencies..."
  "$pip" install -q -r "$ROOT/requirements.txt" \
    || die "pip install -r requirements.txt failed (often: no space on /tmp — TMPDIR is $TMPDIR)"

  # CUDA torch + Triton can SIGSEGV on hosts without an NVIDIA GPU when YOLO loads.
  if ! "$py" - <<'PY' 2>/dev/null
import torch
v = torch.__version__
raise SystemExit(0 if ("+cpu" in v or not torch.cuda.is_available()) else 1)
PY
  then
    log "Installing CPU-only PyTorch wheels..."
    "$pip" uninstall -y torch torchvision torchaudio triton >/dev/null 2>&1 || true
    "$pip" install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu \
      || die "CPU torch install failed"
  fi

  # ultralytics may pull opencv-python (full Qt build). Uninstalling it can
  # delete the shared cv2/ package and leave a broken namespace module behind.
  # Always purge both builds, then force-reinstall headless only.
  "$pip" uninstall -y opencv-python opencv-python-headless >/dev/null 2>&1 || true
  rm -rf "$ROOT/.venv"/lib/python*/site-packages/cv2
  "$pip" install -q --force-reinstall --no-cache-dir 'opencv-python-headless>=4.8,<5' \
    || die "opencv-python-headless install failed"

  # Strip any leftover OpenCV Qt plugins that shadow PyQt5
  for d in "$ROOT/.venv"/lib/python*/site-packages/cv2/qt; do
    [[ -d "$d" ]] && rm -rf "$d"
  done

  # Sanity-check OpenCV actually provides capture APIs
  "$py" - <<'PY' || die "OpenCV is broken in the venv (no cv2.VideoCapture). Re-run after freeing disk space."
import cv2
assert hasattr(cv2, "VideoCapture"), "cv2.VideoCapture missing"
print("OpenCV", cv2.__version__, "OK")
PY
}

ensure_venv

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
for pl in "$ROOT/.venv"/lib/python*/site-packages/PyQt5/Qt5/plugins; do
  if [[ -d "$pl" ]]; then
    export QT_QPA_PLATFORM_PLUGIN_PATH="${QT_QPA_PLATFORM_PLUGIN_PATH:-$pl}"
    break
  fi
done

log "Starting app..."
exec "$ROOT/.venv/bin/python" -m app "$@"
