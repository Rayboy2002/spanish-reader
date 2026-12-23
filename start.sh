#!/usr/bin/env bash
# Start mlx_lm.server + Spanish bridge + LUTE (offline). Ctrl+C stops all three.
set -euo pipefail
cd "$(dirname "$0")"
if [ ! -x .venv/bin/python ]; then
  echo "Missing .venv. Create it with:"
  echo "  uv venv .venv --python 3.14 && uv pip install --python .venv/bin/python -r requirements.txt"
  exit 1
fi
exec .venv/bin/python supervisor.py "$@"
