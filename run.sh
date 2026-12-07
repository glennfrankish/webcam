#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

ensure_venv() {
  if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
    python3 -m venv "$ROOT/.venv"
  fi
  "$ROOT/.venv/bin/pip" install -q -r "$ROOT/requirements.txt"

  # CUDA torch + Triton can SIGSEGV on hosts without an NVIDIA GPU when YOLO loads.
  if ! "$ROOT/.venv/bin/python" - <<'PY' 2>/dev/null
import torch
v = torch.__version__
raise SystemExit(0 if ("+cpu" in v or not torch.cuda.is_available()) else 1)
PY
  then
    "$ROOT/.venv/bin/pip" uninstall -y torch torchvision torchaudio triton >/dev/null 2>&1 || true
    "$ROOT/.venv/bin/pip" install -q torch torchvision --index-url https://download.pytorch.org/whl/cpu
  fi

  # ultralytics may pull opencv-python (Qt); force headless for PyQt5
  "$ROOT/.venv/bin/pip" uninstall -y opencv-python >/dev/null 2>&1 || true
  "$ROOT/.venv/bin/pip" install -q 'opencv-python-headless>=4.8,<5'
  for d in "$ROOT/.venv"/lib/python*/site-packages/cv2/qt; do
    [[ -d "$d" ]] && rm -rf "$d"
  done
}

ensure_venv
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
for pl in "$ROOT/.venv"/lib/python*/site-packages/PyQt5/Qt5/plugins; do
  if [[ -d "$pl" ]]; then
    export QT_QPA_PLATFORM_PLUGIN_PATH="${QT_QPA_PLATFORM_PLUGIN_PATH:-$pl}"
    break
  fi
done
exec "$ROOT/.venv/bin/python" -m app "$@"
