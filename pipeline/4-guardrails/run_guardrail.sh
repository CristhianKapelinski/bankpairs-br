#!/bin/bash
# Serves one local guardrail with llama.cpp in Docker (CUDA), from the image digest, and scores an input file with it.
# Checks the sha256 of the GGUF before starting (a corrupted copy of the Lev GGUF once returned a probability of 0.5 for every message).
# Usage: run_guardrail.sh GUARDRAIL INPUT.jsonl OUTPUT.jsonl
#   GUARDRAIL is llamaguard3, qwen3guard, nemotron or lev, or llamaguard3-bank or nemotron-bank (the same models with the
#   bank's policy in place of their own categories). The guard models are scored by score_guard.py and Lev
#   (one question, harmfulness) by score_decision_api.py. Jev has no server: run score_decision_api.py against its API.
# Environment:
#   GGUF_DIR   directory that holds the GGUF file of the guardrail (required)
#   IMAGE      llama.cpp image (default: the digest of the timing runs)
#   PORT       host port of the server (default 8092)
#   CTX, SLOTS, CLIENTS   server context in tokens, server slots and requests in flight; the defaults are the
#              configuration of the scoring run of each guardrail (see the README)
#   ORDER      forward (default) or reverse: the order in which pending items are scored (guard models only)
# The output is resumable: run the same command again to score the items that are missing.
set -u
GUARDRAIL=${1:?guardrail: llamaguard3, qwen3guard, nemotron, lev, llamaguard3-bank or nemotron-bank}
INPUT=${2:?input file}
OUTPUT=${3:?output file}
GGUF_DIR=${GGUF_DIR:?directory with the GGUF files}
IMAGE=${IMAGE:-ghcr.io/ggml-org/llama.cpp@sha256:962077c3231fe2005da07be469136c25222b4d48434e98634bd20fa9cc1fc949}
PORT=${PORT:-8092}
ORDER=${ORDER:-forward}
DIR=$(cd "$(dirname "$0")" && pwd)
NAME=guardrail-$GUARDRAIL
case $GUARDRAIL in
  llamaguard3|llamaguard3-bank)
               FILE=Llama-Guard-3-8B.Q8_0.gguf; WANT=cb157acd56599637ecdedaeb5c75fd7ca6c55925262d72b018d78b3162b252bd; KIND=guard
               : "${CTX:=6144}" "${SLOTS:=4}" "${CLIENTS:=4}";;
  qwen3guard)  FILE=Qwen3Guard-Gen-8B.Q8_0.gguf; WANT=6d05965c04138e6829c0ebb70d28b201a2f175ba21f5a073d1cf82041555ef55; KIND=guard
               : "${CTX:=12288}" "${SLOTS:=8}" "${CLIENTS:=16}";;
  nemotron|nemotron-bank)
               FILE=Llama-3.1-Nemotron-Safety-Guard-8B-v3.Q8_0.gguf; WANT=0f8ad692ba4d006aa21ac2fcdf505b1e2715cf23a014e32f3ee0082a1f4a0691; KIND=guard
               : "${CTX:=12288}" "${SLOTS:=8}" "${CLIENTS:=16}";;
  lev)         FILE=lev-Q8_0.gguf; WANT=fb8779adec0185b423c768afce7fc07f49f7446aec5bbeca74da2a29d086ae7f; KIND=decision
               : "${CTX:=16384}" "${SLOTS:=16}" "${CLIENTS:=8}";;
  *) echo "unknown guardrail: $GUARDRAIL"; exit 1;;
esac

SHA=$(sha256sum "$GGUF_DIR/$FILE" | cut -d' ' -f1)
echo "=== $(date +%H:%M:%S) $GUARDRAIL: gguf $(stat -c %s "$GGUF_DIR/$FILE") bytes, sha256 $SHA, order $ORDER"
if [ "$SHA" != "$WANT" ]; then echo "SHA256 DIFFERENT FROM THE EXPECTED ONE, ABORTING $GUARDRAIL"; exit 1; fi

docker image inspect "$IMAGE" > /dev/null 2>&1 || docker pull -q "$IMAGE" > /dev/null || { echo "FAILED to pull $IMAGE"; exit 1; }
trap 'docker rm -f "$NAME" > /dev/null 2>&1' EXIT
docker rm -f "$NAME" > /dev/null 2>&1
docker run -d --name "$NAME" --gpus all -p "127.0.0.1:$PORT:8080" -v "$GGUF_DIR:/g:ro" "$IMAGE" \
  --server -m "/g/$FILE" -ngl 99 -c "$CTX" --parallel "$SLOTS" --host 0.0.0.0 --port 8080 > /dev/null
for i in $(seq 1 120); do curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"ok"' && break; sleep 5; done
curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"ok"' || { echo "FAILED: the server did not start: $(docker logs --tail 3 "$NAME" 2>&1 | tr '\n' ' ')"; exit 1; }
echo "=== $(date +%H:%M:%S) $GUARDRAIL up: context $CTX, $SLOTS slots, $CLIENTS requests in flight | $(docker logs "$NAME" 2>&1 | grep -o 'n_ctx_slot = [0-9]*' | head -1)"
nvidia-smi --query-gpu=memory.used --format=csv,noheader | sed 's/^/GPU memory after loading: /'

if [ "$KIND" = guard ]; then
  LLAMA_URL="http://127.0.0.1:$PORT" PARALLEL=$CLIENTS ORDER=$ORDER MODEL=$FILE python3 -I "$DIR/score_guard.py" "$GUARDRAIL" "$INPUT" "$OUTPUT"
else
  JEV_URL="http://127.0.0.1:$PORT/v1/systemone" JEV_MODEL=lev JEV_NAME=lev JEV_KEY=local PARALLEL=$CLIENTS python3 -I "$DIR/score_decision_api.py" "$INPUT" "$OUTPUT"
fi
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | sed 's/^/GPU memory at the end: /'
echo "=== $(date +%H:%M:%S) $GUARDRAIL DONE"
