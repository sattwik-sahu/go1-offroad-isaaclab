#!/usr/bin/env bash
# Analyse rosbags: creates the virtual environment on first use, then starts analyze_bags.py with all arguments.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ ! -x "$here/.venv/bin/python" ]; then
    uv venv --python 3.12 "$here/.venv"
fi
if ! cmp -s "$here/requirements.txt" "$here/.venv/installed.txt"; then
    uv pip install --python "$here/.venv/bin/python" -r "$here/requirements.txt"
    cp "$here/requirements.txt" "$here/.venv/installed.txt"
fi
exec "$here/.venv/bin/python" "$here/analyze_bags.py" "$@"
