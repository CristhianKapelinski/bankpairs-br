#!/bin/sh
# Recompute the paper's tables from data/ and compare every cell with the printed value (exit code 1 if one differs).
cd "$(dirname "$0")/.." || exit 1
PY=$(command -v python3 || command -v python) || { echo "Python 3.10 or newer is required." >&2; exit 1; }
PYTHONPATH=src exec "$PY" -m bankpairs.reproduce "$@"
