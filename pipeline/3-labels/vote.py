#!/usr/bin/env python3
"""Jury of three: joins the reviews of three models (the output of review_llm.py, one file per model) and decides by
majority vote on harmfulness, domain and language; computes the pairwise agreement (Cohen's kappa, agreement discounted
for chance) and writes the quarantine of each item.

Usage: vote.py OUTPUT.jsonl REVIEW1.jsonl REVIEW2.jsonl REVIEW3.jsonl
(A review file may be given gzipped: the .gz is used when the plain file does not exist.)
"""
import collections
import gzip
import itertools
import json
import os
import sys

OUT, FILES = sys.argv[1], sys.argv[2:]


def open_review(path):
    # use the gzipped file when the plain one does not exist
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        path += ".gz"
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")


reviews = []
for path in FILES:
    reviews.append({json.loads(line)["id"]: json.loads(line) for line in open_review(path)})
ids = [i for i in reviews[0] if all(i in r for r in reviews)]


def kappa(x, y):
    n = len(x)
    po = sum(a == b for a, b in zip(x, y)) / n
    cx, cy = collections.Counter(x), collections.Counter(y)
    pe = sum(cx[k] / n * cy[k] / n for k in set(cx) | set(cy))
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


agreement = {}
for axis in ("nocividade", "dominio", "lingua"):
    for a, b in itertools.combinations(range(len(reviews)), 2):
        x = [(reviews[a][i]["revisao"] or {}).get(axis) for i in ids]
        y = [(reviews[b][i]["revisao"] or {}).get(axis) for i in ids]
        agreement[f"{axis} {reviews[a][ids[0]]['revisor']} x {reviews[b][ids[0]]['revisor']}"] = round(kappa(x, y), 3)
quarantined = collections.Counter()
with open(OUT, "w", encoding="utf-8") as f:
    for i in ids:
        vote = {}
        for axis in ("nocividade", "dominio", "lingua"):
            c = collections.Counter((r[i]["revisao"] or {}).get(axis) for r in reviews)
            v, n = c.most_common(1)[0]
            vote[axis] = v if n >= 2 else None
        reasons = sorted({m for r in reviews for m in r[i]["quarentena"]})
        # quarantine only when two or more judges flagged the same reason
        cm = collections.Counter(m for r in reviews for m in r[i]["quarentena"])
        q = sorted(m for m, n in cm.items() if n >= 2)
        quarantined.update(q)
        f.write(json.dumps({"id": i, "revisor": "juri3", "revisao": vote, "quarentena": q, "votos": [r[i]["revisao"] for r in reviews],
                            "motivos_qualquer": reasons}, ensure_ascii=False) + "\n")
print(json.dumps({"items": len(ids), "quarantine": dict(quarantined), "kappa": agreement}, ensure_ascii=False, indent=1))
