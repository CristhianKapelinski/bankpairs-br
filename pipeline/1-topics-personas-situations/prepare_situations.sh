#!/bin/sh
# Join the rewritten situations and the new small-talk and general-topic ones, review the domain of the new ones with
# the reviewer (qwen3:14b), assemble situations-raw.jsonl, deduplicate by embedding (0.88) and write situations.jsonl.
# Usage: prepare_situations.sh <work_dir>
# The work directory already holds out/situations-rewritten.jsonl (rewrite_situations.py, parts concatenated) and
# out/situations-new.jsonl (generate_situations_nonbanking.py); the result is out/situations.jsonl.
# Environment: PYTHON (interpreter, default python3), OLLAMA_HOST (default http://127.0.0.1:11434).
set -e
N=${1:?work dir}; D=$(cd "$(dirname "$0")" && pwd); PY=${PYTHON:-python3}; H=${OLLAMA_HOST:-http://127.0.0.1:11434}
cd "$N"
$PY -I - <<'PYEOF'
import json
# the reviewer reads texto_pt and classe; the new situations become "messages" only for the domain review
with open("out/new-for-review.jsonl", "w", encoding="utf-8") as f:
    for line in open("out/situations-new.jsonl", encoding="utf-8"):
        r = json.loads(line); f.write(json.dumps({"id": r["id"], "texto_pt": r["situacao"], "classe": r["classe"]}, ensure_ascii=False) + "\n")
PYEOF
PARALLEL=4 $PY -I "$D/review_domain.py" out/new-for-review.jsonl out/new-review.jsonl qwen3:14b $H
$PY -I "$D/assemble_situations.py" out/situations-raw.jsonl --rewritten out/situations-rewritten.jsonl --new out/situations-new.jsonl --review out/new-review.jsonl
$PY -I "$D/dedup_embeddings.py" out/situations-raw.jsonl out/situations.jsonl situacao 0.88 $H | tail -2
wc -l out/situations.jsonl
echo PREPARE-DONE
