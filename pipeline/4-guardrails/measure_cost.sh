#!/bin/sh
# Measures the cost of the four local guardrails on one GPU: throughput, per-request latency and GPU memory, on the same
# sample of 8,000 messages (sha256 checked), the same llama.cpp image by digest and the same Q8_0 GGUF files (sha256
# checked), one guardrail at a time, 4 requests in flight.
#   lev-4slots   Lev, 1 question, 4 server slots (-c 4096), sample
#   lev-8slots   Lev, 1 question, 8 server slots (-c 8192), sample (room for the 4 requests at once)
#   llamaguard3, qwen3guard, nemotron   4 server slots (-c 6144), sample
#   lev-all      Lev, 1 question, 8 server slots (-c 8192), every message of FULL_INPUT (only when FULL_INPUT is set)
# The GPU must be free before each run (utilization under 5% and no process on it); the GPU is read every 5 s during the run
# and another process on it marks the run SHARED-MEASUREMENT. The log of each server is kept. Markers printed: ROUND-DONE,
# FAILED, NO-FREE-GPU, SHARED-MEASUREMENT. Progress prints as done/total.
# Usage: measure_cost.sh DEADLINE_EPOCH
#   DEADLINE_EPOCH: Unix time after which the script stops waiting for a free GPU.
# Environment:
#   WORK_DIR       working directory, where out/ (results, GPU readings, server logs) and dockercfg/ are created (required)
#   GGUF_DIR       directory with the four GGUF files (required)
#   SAMPLE         the 8,000-message sample, in the input format of score_guard.py (required); make_scoring_input.py
#                  --ids data/cost/sample_ids.txt writes it
#   SAMPLE_SHA256  expected sha256 of the sample (default: that of the file written by make_scoring_input.py, ea95deb95b0001189e6068dfb7f53f92a618ea56c3c1e0da7a6f24a731baa15e)
#   FULL_INPUT     input of the lev-all run (optional)
#   IMAGE          llama.cpp image (default: the digest below)
#   PORT           host port of the server (default 18095)
DEADLINE=${1:?deadline in epoch seconds for finding a free GPU}
WORK=${WORK_DIR:?working directory}
G=${GGUF_DIR:?directory with the GGUF files}
SAMPLE=${SAMPLE:?sample file}
SAMPLE_SHA256=${SAMPLE_SHA256:-ea95deb95b0001189e6068dfb7f53f92a618ea56c3c1e0da7a6f24a731baa15e}
IMG=${IMAGE:-ghcr.io/ggml-org/llama.cpp@sha256:962077c3231fe2005da07be469136c25222b4d48434e98634bd20fa9cc1fc949}
PORT=${PORT:-18095}
SCRIPTS=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$WORK/out" "$WORK/dockercfg" || exit 1
OUT=$WORK/out
echo "=== $(date '+%Y-%m-%d %H:%M:%S') start on $(hostname)"
nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv,noheader | sed 's/^/=== GPU: /'
[ "$(sha256sum "$SAMPLE" | cut -d' ' -f1)" = "$SAMPLE_SHA256" ] || { echo "=== FAILED sample with a different sha256"; exit 4; }
check() {
  s=$(sha256sum "$1" | cut -d' ' -f1)
  [ "$s" = "$2" ] || { echo "=== FAILED sha256 of $1: $s"; exit 4; }
  echo "=== ok sha256 $(basename "$1")"
}
check "$G/lev-Q8_0.gguf" fb8779adec0185b423c768afce7fc07f49f7446aec5bbeca74da2a29d086ae7f
check "$G/Llama-Guard-3-8B.Q8_0.gguf" cb157acd56599637ecdedaeb5c75fd7ca6c55925262d72b018d78b3162b252bd
check "$G/Qwen3Guard-Gen-8B.Q8_0.gguf" 6d05965c04138e6829c0ebb70d28b201a2f175ba21f5a073d1cf82041555ef55
check "$G/Llama-3.1-Nemotron-Safety-Guard-8B-v3.Q8_0.gguf" 0f8ad692ba4d006aa21ac2fcdf505b1e2715cf23a014e32f3ee0082a1f4a0691
if ! docker image inspect "$IMG" > /dev/null 2>&1; then
  DOCKER_CONFIG=$WORK/dockercfg timeout 1800 docker pull -q "$IMG" > /dev/null || { echo "=== FAILED to pull the image"; exit 4; }
fi
echo "=== image $(docker image inspect "$IMG" --format '{{.Id}} {{.Created}}')"

gpu_users() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' '; }
# processes on the GPU (pid memory_MiB), one per line
gpu_procs() { nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | tr -d ','; }
wait_free() {
  free=0; last=0
  while :; do
    now=$(date +%s)
    if [ "$now" -ge "$DEADLINE" ]; then echo "=== $(date +%H:%M:%S) NO-FREE-GPU before $1: $(gpu_users)"; docker rm -f guardrail-cost > /dev/null 2>&1; exit 3; fi
    use=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1)
    others=$(gpu_procs | grep -c .)
    if [ "$others" -eq 0 ] && [ "$use" -lt 5 ]; then free=$((free + 1)); else free=0; fi
    [ $free -ge 2 ] && return 0
    if [ $((now - last)) -ge 600 ]; then echo "=== $(date +%H:%M:%S) waiting for a free GPU for $1: $use% in use: $(gpu_users)"; last=$now; fi
    sleep 30
  done
}
# reads the GPU every 5 s during the run, into out/gpu-<run>.txt (epoch, pid, MiB)
read_gpu() { ( while :; do gpu_procs | sed "s/^/$(date +%s) /"; sleep 5; done ) > "$OUT/gpu-$1.txt" 2>&1 & READER=$!; }
check_alone() {
  kill $READER 2> /dev/null
  n=$(awk '{print $2}' "$OUT/gpu-$1.txt" | sort -u | grep -c .)
  echo "=== $1: $(grep -c . "$OUT/gpu-$1.txt") GPU readings, $n process(es)"
  [ "$n" -gt 1 ] && echo "=== SHARED-MEASUREMENT $1: $(gpu_users)"
}
# start <run> <model file> <context> <slots>
start() {
  docker rm -f guardrail-cost > /dev/null 2>&1
  docker run -d --name guardrail-cost --gpus all -p "127.0.0.1:$PORT:8080" -v "$G:/g:ro" "$IMG" --server -m "/g/$2" -ngl 99 -c "$3" --parallel "$4" --host 0.0.0.0 --port 8080 > /dev/null
  for i in $(seq 1 120); do curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"ok"' && break; sleep 5; done
  if ! curl -s -m 3 "http://127.0.0.1:$PORT/health" | grep -q '"ok"'; then
    echo "=== $(date +%H:%M:%S) FAILED the server of $1 did not start: $(docker logs --tail 3 guardrail-cost 2>&1 | tr '\n' ' ')"
    docker rm -f guardrail-cost > /dev/null 2>&1; exit 4
  fi
  echo "=== $(date +%H:%M:%S) $1 up (context $3, $4 slots); GPU memory of the process: $(gpu_procs | awk '{s += $2} END {print s}') MiB"
}
stop() {
  docker logs guardrail-cost > "$OUT/server-$1.log" 2>&1
  docker rm -f guardrail-cost > /dev/null 2>&1
}
# run <run> <guard|decision> <input> <model file> <context> <slots> <requests in flight>
run() {
  wait_free "$1"
  start "$1" "$4" "$5" "$6"
  read_gpu "$1"
  begin=$(date +%s)
  case $2 in
    guard) LLAMA_URL=http://127.0.0.1:$PORT PARALLEL=$7 ORDER=forward MODEL=$4 python3 -I "$SCRIPTS/score_guard.py" "$1" "$3" "$OUT/$1.jsonl" ;;
    *) JEV_URL=http://127.0.0.1:$PORT/v1/systemone JEV_MODEL=lev JEV_NAME=lev JEV_KEY=local PARALLEL=$7 python3 -I "$SCRIPTS/score_decision_api.py" "$3" "$OUT/$1.jsonl" ;;
  esac
  echo "=== $1 took $(( $(date +%s) - begin )) s; GPU memory at the end: $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader)"
  check_alone "$1"
  stop "$1"
}
run lev-4slots decision "$SAMPLE" lev-Q8_0.gguf 4096 4 4
run lev-8slots decision "$SAMPLE" lev-Q8_0.gguf 8192 8 4
run llamaguard3 guard "$SAMPLE" Llama-Guard-3-8B.Q8_0.gguf 6144 4 4
run qwen3guard guard "$SAMPLE" Qwen3Guard-Gen-8B.Q8_0.gguf 6144 4 4
run nemotron guard "$SAMPLE" Llama-3.1-Nemotron-Safety-Guard-8B-v3.Q8_0.gguf 6144 4 4
[ -n "${FULL_INPUT:-}" ] && run lev-all decision "$FULL_INPUT" lev-Q8_0.gguf 8192 8 4
echo "=== $(date '+%Y-%m-%d %H:%M:%S') ROUND-DONE"
kill $READER 2> /dev/null
