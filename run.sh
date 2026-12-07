#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
if [[ ! -x "$ROOT/.venv/bin/python" ]]; then
  python3 -m venv "$ROOT/.venv"
  "$ROOT/.venv/bin/pip" install -r "$ROOT/requirements.txt"
  # opencv-python (non-headless) ships Qt plugins that break PyQt5
  "$ROOT/.venv/bin/pip" uninstall -y opencv-python >/dev/null 2>&1 || true
  "$ROOT/.venv/bin/pip" install 'opencv-python-headless>=4.8,<5'
fi
# Prefer PyQt5 platforms if OpenCV left qt plugins behind
CV2_QT="$ROOT/.venv/lib/python3.11/site-packages/cv2/qt"
if [[ -d "$CV2_QT" ]]; then
  rm -rf "$CV2_QT"
fi
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
exec "$ROOT/.venv/bin/python" -m app "$@"
