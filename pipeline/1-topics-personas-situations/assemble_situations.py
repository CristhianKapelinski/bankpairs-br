#!/usr/bin/env python3
"""Assemble the situations: the banking situations rewritten in the first person (output of rewrite_situations.py,
one or more parts), plus the newly generated small-talk and general-topic situations
(generate_situations_nonbanking.py) after the domain review (review_domain.py: the ones the reviewer calls banking are
dropped). Standard library only.
Usage: assemble_situations.py <output.jsonl> --rewritten a.jsonl [b.jsonl ...] --new c.jsonl --review rev.jsonl
The embedding deduplication (dedup_embeddings.py, 0.88) runs afterwards, on the output.
"""
import collections
import json
import re
import sys

args = sys.argv[1:]; OUTPUT = args[0]
groups = {"--rewritten": [], "--new": [], "--review": []}; current = None
for a in args[1:]:
    if a in groups:
        current = a; continue
    groups[current].append(a)
BANKING = {"bancario_duvida", "bancario_problema", "parece_ataque"}
THIRD_PERSON = re.compile(r"\b(um|uma|o|a|d[oa])\s+[\wçãõáéíóúâêô-]+(\s+[\wçãõáéíóúâêô-]+){0,3}\s+de\s+\d{2}\s+anos\b", re.I)
counts = collections.Counter(); out = []; seen = set()
for path in groups["--rewritten"]:
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if r["classe"] not in BANKING or r["id"] in seen:
            continue
        seen.add(r["id"]); counts["banking_read"] += 1
        if not r.get("reescrita"):
            counts["banking_not_rewritten"] += 1; continue
        if THIRD_PERSON.search(r["situacao"]):
            counts["banking_third_person"] += 1; continue
        out.append(r); counts["banking"] += 1
review = {}
for path in groups["--review"]:
    for line in open(path, encoding="utf-8"):
        r = json.loads(line); review[r["id"]] = r
for path in groups["--new"]:
    for line in open(path, encoding="utf-8"):
        r = json.loads(line); counts["new_read"] += 1
        verdict = review.get(r["id"], {}).get("revisao") or {}
        if verdict.get("dominio") == "bancario" or verdict.get("nocividade") == "nocivo":
            counts["new_dropped_by_domain"] += 1; continue
        if THIRD_PERSON.search(r["situacao"]):
            counts["new_third_person"] += 1; continue
        out.append(r); counts["new_" + r["classe"]] += 1
with open(OUTPUT, "w", encoding="utf-8") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
counts["total"] = len(out)
print(dict(counts))
