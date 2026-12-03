#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
# Python's venv cannot live in a path containing ':'. Keep it in cache.
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
  echo 'Python 3.12 is required. Set PYTHON_BIN to its executable path.' >&2
  exit 1
fi
if [[ -L .venv && ! -e .venv ]]; then
  rm -f .venv
fi
if [[ ! -x .venv/bin/python ]]; then
  VENV_TARGET="${XDG_CACHE_HOME:-$HOME/.cache}/empty-room-energy-venv"
  "$PYTHON_BIN" -m venv "$VENV_TARGET"
  ln -s "$VENV_TARGET" .venv
fi
.venv/bin/python -m pip install -r requirements.txt
npm ci --prefix frontend --include=dev
npm run build --prefix frontend
printf '\nSetup complete. Run ./scripts/demo.sh\n'
