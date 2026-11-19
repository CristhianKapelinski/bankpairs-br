#!/bin/sh
# Pilot on one machine: 100 calls (about 500 benign messages), their counterparts, and the assembly of the pairs with the
# form rules and the typing noise. The pilot of the run of record also measured the form quality and the diversity of
# the pairs and ran the labelling stage; those stages are not part of this directory.
# Usage: run_pilot.sh <workdir> [n_calls]   (<workdir>/personas.jsonl[.gz] and situations.jsonl[.gz] already there)
# Environment: OLLAMA_HOST (default http://127.0.0.1:11434), MODEL (default qwen3:14b), PYTHON (default python3).
set -e
WORK=${1:?workdir}
CALLS=${2:-100}
HERE=$(cd "$(dirname "$0")" && pwd)
PYTHON=${PYTHON:-python3}
HOST=${OLLAMA_HOST:-http://127.0.0.1:11434}
MODEL=${MODEL:-qwen3:14b}
mkdir -p "$WORK/pilot"
cd "$WORK"
BENIGN_PARALLEL=4 "$PYTHON" -I "$HERE/generate_benign.py" personas.jsonl situations.jsonl pilot/candidates.jsonl "$HOST" "$MODEL" "$CALLS" 0:1
grep -v call_done pilot/candidates.jsonl > pilot/messages.jsonl
COUNTERPART_PARALLEL=4 "$PYTHON" -I "$HERE/generate_counterparts.py" pilot/messages.jsonl pilot/counterparts.jsonl "$HOST" "$MODEL"
"$PYTHON" -I "$HERE/build_pairs.py" pilot/messages.jsonl pilot/counterparts.jsonl pilot/pairs.jsonl pilot/labelling_input.jsonl pilot/pair_rules.json
echo PILOT-DONE
