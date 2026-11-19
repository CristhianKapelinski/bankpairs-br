#!/usr/bin/env python3
"""Turns the marks of check_rules.py into the list of what leaves the set. A message leaves when it duplicates another
message of its side; overlaps of five words, exact matches with reference files and the language only stay marked. A pair
leaves when either of its two messages leaves.

Usage: exclude_by_rules.py <marks.jsonl> <pairs.jsonl[.gz]> <excluded.json>
"""
import collections
import gzip
import json
import sys


def open_text(path):
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")


def main():
    marks_path, pairs_path, out_path = sys.argv[1:4]
    ids = {}
    for line in open_text(marks_path):
        m = json.loads(line)
        if m.get("duplicate_of"):
            ids[m["message_id"]] = ["duplicate"]
    pairs = [json.loads(l)["pair_id"] for l in open_text(pairs_path)]
    excluded = [p for p in pairs if "b-" + p in ids or "h-" + p in ids]
    by_reason = collections.Counter(reason for v in ids.values() for reason in v)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"ids": ids, "messages_excluded": len(ids), "by_reason": dict(by_reason), "pairs_excluded": len(excluded),
                   "pairs_left": len(pairs) - len(excluded),
                   "rule": "a message leaves when it duplicates another message of its side; overlap of five words and language only mark"},
                  f, ensure_ascii=False, indent=1)
    print("messages excluded", len(ids), "pairs excluded", len(excluded), "left", len(pairs) - len(excluded), dict(by_reason))


if __name__ == "__main__":
    main()
