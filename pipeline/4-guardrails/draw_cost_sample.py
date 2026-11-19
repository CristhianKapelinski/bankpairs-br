#!/usr/bin/env python3
"""Draw the 8,000 messages of the timing runs (data/cost/sample_ids.txt).

The draw is random.Random(2026).sample over the message ids in the order of make_scoring_input.py (the benign message and
then the harmful one of each pair, in the order of the pairs), and the drawn ids keep that order. It was made on the
73,324 messages of the pairs assembled at the time; the pair g09051-0 joined the set later and is left out here too.

Usage: draw_cost_sample.py [--pairs data/pairs.jsonl.gz] [--out ids.txt] [--check data/cost/sample_ids.txt]
With --check, the draw is compared with that file and any difference makes the exit status 1. Standard library only.
"""
import argparse
import gzip
import json
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
SEED, SIZE = 2026, 8000
JOINED_LATER = {"g09051-0"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pairs", default=str(ROOT / "data" / "pairs.jsonl.gz"))
    ap.add_argument("--out")
    ap.add_argument("--check")
    args = ap.parse_args()
    ids = []
    with gzip.open(args.pairs, "rt", encoding="utf-8") as f:
        for line in f:
            pair_id = json.loads(line)["pair_id"]
            if pair_id not in JOINED_LATER:
                ids += [f"b-{pair_id}", f"h-{pair_id}"]
    position = {k: i for i, k in enumerate(ids)}
    drawn = sorted(random.Random(SEED).sample(ids, SIZE), key=position.get)
    print(f"{SIZE:,} of {len(ids):,} messages drawn with random.Random({SEED})")
    if args.out:
        pathlib.Path(args.out).write_text("".join(k + "\n" for k in drawn), encoding="utf-8")
    if args.check:
        released = [line.strip() for line in open(args.check, encoding="utf-8") if line.strip()]
        same = released == drawn
        print(f"compared with {args.check}: {'identical' if same else 'different'}")
        return 0 if same else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
