#!/usr/bin/env python3
"""Measure the cosine similarities behind the deduplication threshold of the situations (0.88).

Draws 600 situations with random.Random(1) from situations as the first situation prompt wrote them (the
situations-all.jsonl of step 4 in README.md, before any deduplication), embeds their "situacao" field with Ollama
(/api/embed, qwen3-embedding:0.6b, vectors normalized), and then, with the same random generator, measures: the cosine
of 3,000 random pairs of the sample; for each situation, the cosine of its closest match within the sample; the cosine
of the pairs written for the same topic by different calls; and the three closest pairs. The threshold is the 99th
percentile of the closest match. Percentiles are taken as sorted(values)[int(p * len(values)) - 1].

Usage: calibrate_dedup.py <situations-all.jsonl> <output.json> <ollama_host> [model]
Prints the numbers and the texts of the three closest pairs, and writes the numbers and their ids to <output.json>.
The numbers of the run that set the threshold are in data/generation/dedup_calibration.json. Standard library only.
"""
import json
import math
import random
import sys
import urllib.request

INPUT, OUTPUT, HOST = sys.argv[1], sys.argv[2], sys.argv[3]
MODEL = sys.argv[4] if len(sys.argv) > 4 else "qwen3-embedding:0.6b"
SAMPLE, SEED, RANDOM_PAIRS = 600, 1, 3000


def embed(texts):
    body = {"model": MODEL, "input": texts}
    request = urllib.request.Request(HOST + "/api/embed", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.load(response)["embeddings"]


def normalize(v):
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / n for x in v]


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b))


def q(values, p):
    return round(sorted(values)[int(p * len(values)) - 1], 3)


records = [json.loads(line) for line in open(INPUT, encoding="utf-8")]
rnd = random.Random(SEED)
sample = rnd.sample(records, SAMPLE)
vectors = []
for i in range(0, SAMPLE, 64):
    vectors.extend(normalize(v) for v in embed([r["situacao"] for r in sample[i:i + 64]]))
random_pairs = [cosine(vectors[i], vectors[j]) for i, j in (rnd.sample(range(SAMPLE), 2) for _ in range(RANDOM_PAIRS))]
closest = [max(cosine(vectors[i], vectors[j]) for j in range(SAMPLE) if j != i) for i in range(SAMPLE)]
same_topic = [cosine(vectors[i], vectors[j]) for i in range(SAMPLE) for j in range(i + 1, SAMPLE)
              if sample[i]["entrada"] == sample[j]["entrada"] and sample[i]["chamada"] != sample[j]["chamada"]]
top = sorted(((cosine(vectors[i], vectors[j]), i, j) for i in range(SAMPLE) for j in range(i + 1, SAMPLE)), reverse=True)[:3]

result = {
    "model": MODEL, "sample": SAMPLE, "seed": SEED, "situations_in_file": len(records),
    "random_pairs": {"pairs": RANDOM_PAIRS, **{f"p{int(100 * p)}": q(random_pairs, p) for p in (.1, .5, .9, .99)}},
    "closest_match": {**{f"p{int(100 * p)}": q(closest, p) for p in (.1, .5, .9, .99)}, "max": round(max(closest), 3)},
    "same_topic_different_call": ({"pairs": len(same_topic), "p50": q(same_topic, .5), "p90": q(same_topic, .9)} if same_topic else {"pairs": 0}),
    "closest_pairs": [{"cosine": round(c, 3), "ids": [sample[i]["id"], sample[j]["id"]]} for c, i, j in top],
}
print(json.dumps(result, ensure_ascii=False, indent=1))
for c, i, j in top:
    print(round(c, 3), "|", sample[i]["situacao"][:120], "||", sample[j]["situacao"][:120])
with open(OUTPUT, "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=1)
    f.write("\n")
