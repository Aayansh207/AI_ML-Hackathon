#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
[[ -f artifacts/replay.sqlite && -f frontend/dist/index.html ]] || { echo 'Missing artifacts or frontend. Run scripts/setup.sh and python -m energy.build.'; exit 1; }
echo 'Stillroom: http://127.0.0.1:8000 — frozen replay, no training or external API.'
exec .venv/bin/python -m uvicorn energy.api:app --host 127.0.0.1 --port "${PORT:-8000}"
