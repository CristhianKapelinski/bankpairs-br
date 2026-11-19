#!/usr/bin/env python3
"""Collects the counts of the generation and of the rules into the single file data/generation/rules.json.

Usage: collect_counts.py --candidates <candidates.jsonl> --pair-rules <pair_rules.json> --excluded <excluded.json>
                         --personas <personas.jsonl[.gz]> --situations <situations.jsonl[.gz]> --calls <n_calls>
                         [--seed <seed>] --out <rules.json>
--candidates is the output of generate_benign.py with its marker lines (the counts of messages rejected while filling a
call are in the markers), --pair-rules the output of build_pairs.py, --excluded the output of exclude_by_rules.py.
The personas and situations are the inputs of generate_benign.py (data/generation/personas.jsonl.gz and
situations.jsonl.gz): the draw of the calls is replayed from the seed to count the calls whose register is the persona's,
which includes the calls that kept no message and so left no marker.
"""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_benign  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--candidates", required=True)
    ap.add_argument("--pair-rules", required=True)
    ap.add_argument("--excluded", required=True)
    ap.add_argument("--personas", required=True)
    ap.add_argument("--situations", required=True)
    ap.add_argument("--calls", type=int, required=True)
    ap.add_argument("--seed", type=int, default=generate_benign.DEFAULT_SEED)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rejected = collections.Counter()
    with open(args.candidates, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("marker") == "call_done":
                rejected.update(r["rejected"])
    personas = [generate_benign.normalize(json.loads(l)) for l in generate_benign.open_text(args.personas)]
    situations = [json.loads(l) for l in generate_benign.open_text(args.situations)]
    calls = generate_benign.draw_calls(personas, situations, args.calls, args.seed)
    with open(args.pair_rules, encoding="utf-8") as f:
        pair_rules = json.load(f)
    with open(args.excluded, encoding="utf-8") as f:
        excluded = json.load(f)
    out = {
        "generation": {"calls": args.calls, "messages_per_call": 5, "messages_requested": 5 * args.calls,
                       "calls_register_from_persona": sum(c["register_from_persona"] for c in calls)},
        "benign_filter": {"rejected_length": rejected["length"], "rejected_near_copy": rejected["near_copy"],
                          "rejected_form": rejected["form"]},
        "pair_rules": pair_rules,
        "final_duplicate_check": {"messages_excluded": excluded["messages_excluded"], "pairs_excluded": excluded["pairs_excluded"],
                                  "pairs_left": excluded["pairs_left"]},
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
