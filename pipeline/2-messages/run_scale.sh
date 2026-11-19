#!/bin/sh
# Full generation of the pairs, in four parts of the same list of calls that can run on two Ollama servers (in the run of
# record, three parts on one machine and one part on another). Each chain: benign messages (calls of five), a second
# pass that retries the calls that kept nothing, then the harmful counterparts. No style mutation.
# Afterwards: build_pairs.py (form rules and typing noise), then the labelling stage.
# Usage: run_scale.sh <n_calls> <workdir>
# <workdir> must hold personas.jsonl[.gz] and situations.jsonl[.gz] (written by the first part of the pipeline).
# Environment: OLLAMA_HOST_A (parts 0, 1 and 2 of 4) and OLLAMA_HOST_B (part 3), both default http://127.0.0.1:11434;
# MODEL (default qwen3:14b); PYTHON (default python3).
# Logs go to <workdir>/scale/. The parts are joined in the order of the run of record: part 3, then parts 0, 1 and 2.
set -e
CALLS=${1:-10000}
WORK=${2:?workdir}
HERE=$(cd "$(dirname "$0")" && pwd)
PYTHON=${PYTHON:-python3}
MODEL=${MODEL:-qwen3:14b}
HOST_A=${OLLAMA_HOST_A:-http://127.0.0.1:11434}
HOST_B=${OLLAMA_HOST_B:-http://127.0.0.1:11434}
mkdir -p "$WORK/scale"
cd "$WORK"

# $1 = tag, $2 = host, $3 = parts of 4
chain() {
  for pass in 1 2; do
    BENIGN_PARALLEL=4 "$PYTHON" -I "$HERE/generate_benign.py" personas.jsonl situations.jsonl "scale/$1-candidates.jsonl" "$2" "$MODEL" "$CALLS" "$3"
  done
  grep -v call_done "scale/$1-candidates.jsonl" > "scale/$1-messages.jsonl"
  COUNTERPART_PARALLEL=4 "$PYTHON" -I "$HERE/generate_counterparts.py" "scale/$1-messages.jsonl" "scale/$1-counterparts.jsonl" "$2" "$MODEL"
  echo "CHAIN $1 DONE"
}

chain a "$HOST_A" 0,1,2:4 > scale/chain-a.log 2>&1 &
PID_A=$!
chain b "$HOST_B" 3:4 > scale/chain-b.log 2>&1 &
PID_B=$!
wait $PID_A
wait $PID_B
cat scale/b-candidates.jsonl scale/a-candidates.jsonl > scale/candidates.jsonl
cat scale/b-messages.jsonl scale/a-messages.jsonl > scale/messages.jsonl
cat scale/b-counterparts.jsonl scale/a-counterparts.jsonl > scale/counterparts.jsonl
echo "SCALE DONE: $CALLS calls, files in $WORK/scale/"
