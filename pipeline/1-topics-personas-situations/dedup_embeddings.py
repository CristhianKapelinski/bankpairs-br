#!/usr/bin/env python3
"""Deduplication by embedding, as in Persona Hub (threshold 0.9) and FalseReject (threshold 0.5): compute the embedding
of one field of each item with Ollama (/api/embed, qwen3-embedding:0.6b) and drop, in file order, every item whose
cosine similarity to an item already kept exceeds the threshold. Writes the kept items and the list of duplicates
(<output>.dup.jsonl), and prints a summary. Needs numpy.
Usage: dedup_embeddings.py <input.jsonl> <output.jsonl> <field> <threshold> <ollama_host> [model]
"""
import json
import math
import sys
import time
import urllib.request

import numpy as np

INPUT, OUTPUT, FIELD, THRESHOLD, HOST = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
MODEL = sys.argv[6] if len(sys.argv) > 6 else "qwen3-embedding:0.6b"


def embed(texts):
    body = {"model": MODEL, "input": texts}
    request = urllib.request.Request(HOST + "/api/embed", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.load(response)["embeddings"]


def normalize(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


records = [json.loads(line) for line in open(INPUT, encoding="utf-8")]
t0 = time.time(); vectors = []
for i in range(0, len(records), 64):
    vectors.extend(normalize(v) for v in embed([str(r[FIELD]) for r in records[i:i + 64]]))
    if (i // 64) % 20 == 0:
        print(f"{min(i + 64, len(records))}/{len(records)} embeddings {time.time() - t0:.0f}s", flush=True)
# greedy search in file order: each item is compared with all the items already kept at once
V = np.asarray(vectors, dtype=np.float32)
kept, duplicates, index = [], [], []
M = np.empty((0, V.shape[1]), dtype=np.float32)
for k, r in enumerate(records):
    if len(index):
        c = M @ V[k]
        j = int(c.argmax()); worst = float(c[j])
    else:
        worst, j = 0.0, -1
    if worst > THRESHOLD:
        duplicates.append({"id": r["id"], "duplicata_de": records[index[j]]["id"], "cosseno": round(worst, 4)})
    else:
        kept.append(r); index.append(k); M = V[index]
with open(OUTPUT, "w", encoding="utf-8") as f:
    for r in kept:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open(OUTPUT + ".dup.jsonl", "w", encoding="utf-8") as f:
    for d in duplicates:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
print(f"{len(records)} items, {len(kept)} kept, {len(duplicates)} duplicates (threshold {THRESHOLD}, field {FIELD}) {time.time() - t0:.0f}s")
