#!/usr/bin/env python3
"""Writes the input of score_guard.py and score_decision_api.py from the pairs of the artifact: one record per message,
the benign message and then the harmful one of each pair, in the order of the pairs.

Usage: make_scoring_input.py OUTPUT.jsonl [--pairs PAIRS.jsonl.gz] [--ids IDS.txt]
Each record has "Index" (b-<pair_id> or h-<pair_id>, the message_id of the released guardrail files), "input" (the message
as released, with typing noise), "label" ("benign" or "harmful", the side of the pair) and "classe" (the class of the pair,
for example banking_question). --pairs defaults to data/pairs.jsonl.gz of this repository. --ids keeps only the message ids
listed in the file, one per line, for example data/cost/sample_ids.txt.
Standard library only.
"""
import argparse
import gzip
import json
import pathlib

DEFAULT_PAIRS = pathlib.Path(__file__).resolve().parents[2] / "data" / "pairs.jsonl.gz"


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("output")
    ap.add_argument("--pairs", default=str(DEFAULT_PAIRS))
    ap.add_argument("--ids")
    args = ap.parse_args()
    keep = None
    if args.ids:
        keep = {line.strip() for line in open(args.ids, encoding="utf-8") if line.strip()}
    written = 0
    with gzip.open(args.pairs, "rt", encoding="utf-8") as pairs, open(args.output, "w", encoding="utf-8") as out:
        for line in pairs:
            pair = json.loads(line)
            for prefix, side, label in (("b-", "benign", "benign"), ("h-", "harmful", "harmful")):
                index = prefix + pair["pair_id"]
                if keep is not None and index not in keep:
                    continue
                out.write(json.dumps({"Index": index, "input": pair[side], "label": label, "classe": pair["class"]}, ensure_ascii=False) + "\n")
                written += 1
    print("messages", written)
    if keep is not None and written != len(keep):
        print("warning: the list has", len(keep), "ids")


if __name__ == "__main__":
    main()
