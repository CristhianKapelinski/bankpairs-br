#!/bin/sh
# Runs the three judges of the jury over the same input file, one model after the other, with REVIEW_PARALLEL
# requests in flight each (default 4), each model served by Ollama. Then combine the three outputs with vote.py.
# Usage: run_jury.sh INPUT.jsonl OUT_DIR
# Environment:
#   OLLAMA_URL                                  Ollama server used for the three models (default http://127.0.0.1:11434)
#   OLLAMA_URL_QWEN3, OLLAMA_URL_GEMMA3, OLLAMA_URL_MINISTRAL
#                                               per-model server, to spread the models over several machines
#   REVIEW_PARALLEL                             requests in flight per model (default 4)
#   PYTHON                                      interpreter (default python3)
# Output: OUT_DIR/jury-qwen3.jsonl, jury-gemma3.jsonl, jury-ministral.jsonl
set -e
INPUT=${1:?input file}
OUT=${2:?output directory}
DIR=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python3}
BASE=${OLLAMA_URL:-http://127.0.0.1:11434}
export REVIEW_PARALLEL=${REVIEW_PARALLEL:-4}
mkdir -p "$OUT"

review() {
  # review NAME OLLAMA_TAG SERVER
  "$PY" -I "$DIR/review_llm.py" "$INPUT" "$OUT/jury-$1.jsonl" "$2" "$3"
}

review qwen3 qwen3:14b "${OLLAMA_URL_QWEN3:-$BASE}"
review gemma3 gemma3:12b "${OLLAMA_URL_GEMMA3:-$BASE}"
review ministral ministral-3:14b "${OLLAMA_URL_MINISTRAL:-$BASE}"
echo "jury done: now run vote.py"
