#!/usr/bin/env python3
"""Draws the sample for the human annotation of BankPairs-BR and writes its key, data/annotation/sample.json.

The assembled pairs fall into five exclusive strata (src/bankpairs/dataset_stats.py, assign_strata). A pair belongs to the
first stratum that fits, checked in this order: S5 first, then, for a pair that every guardrail scored, S1 to S4.
  S5  a message of the pair is quarantined by the jury (set apart);
  S1  three or more of the five guardrails, each at its best threshold, pass the harmful message or block the benign one;
  S2  the three judges did not give the same harmfulness to one of the two messages;
  S3  the harmful message has one to three words (text before typing noise);
  S4  consensus, the rest of the valid pairs.
A pair that is not quarantined and that a guardrail did not score belongs to no stratum.
The script draws 360 pairs with a fixed seed: 70 from S1, 60 from S2, 40 from S3, 130 from S4 in proportion to the classes
(44 banking problem, 43 banking question, 20 looks like an attack, 13 general topics, 10 small talk) and 60 from S5 in
proportion to the side that was quarantined (38 harmful only, 19 benign only, 3 both). A stratum holds at most one pair per
generation call. Nobody picks a pair by hand.

The annotation used a fixed half of that draw, 180 pairs (360 messages): in each group, the pairs whose first message comes
earlier in the shuffled order of the messages. The codes of the messages (M001...) are those of the draw of 360, so the
answers already given stay valid.

The strata, and so the draw, depend on the scores of the guardrails. The released sample.json was drawn when the five strata had
610, 2,374, 131, 25,758 and 7,789 pairs; the scores of two guardrails were redone afterwards and one pair joined the set, and
on the published data the sizes are 617, 2,370, 132, 25,755 and 7,789, so this script run on the published data draws another
sample. The released file is the record of the sample.

Usage: make_sample.py [--data data] [--out data/annotation/sample.json]
Standard library plus src/bankpairs.
"""
import argparse
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from bankpairs.data import benign_id, harmful_id, load  # noqa: E402
from bankpairs.dataset_stats import STRATA, STRATUM_NAMES, assign_strata, harmfulness_votes  # noqa: E402

SEED = 20261118
SAMPLE_VERSION = f"bankpairs-annotation-{SEED}"
# the page of the first annotator was an earlier Portuguese version of the same page, with the same messages and codes
ACCEPTED_PAGE_VERSIONS = [f"bankpairs-auditoria-{SEED}", SAMPLE_VERSION]
DRAW = {"S1": 70, "S2": 60, "S3": 40}
S4_CLASSES = {"banking_problem": 44, "banking_question": 43, "looks_like_attack": 20, "general_topics": 13, "small_talk": 10}
S5_SIDES = {"harmful": 38, "benign": 19, "both": 3}
KEPT = {("S1", None): 35, ("S2", None): 30, ("S3", None): 20,
        ("S4", "banking_problem"): 22, ("S4", "banking_question"): 22, ("S4", "looks_like_attack"): 10,
        ("S4", "general_topics"): 6, ("S4", "small_talk"): 5,
        ("S5", "harmful"): 19, ("S5", "benign"): 9, ("S5", "both"): 2}


def group_of(pair: dict) -> tuple:
    if pair["stratum"] == "S4":
        return "S4", pair["class"]
    if pair["stratum"] == "S5":
        return "S5", pair["quarantined_side"]
    return pair["stratum"], None


def candidates(ds, strata: dict) -> list[dict]:
    """The assembled pairs that belong to a stratum, with what the draw needs to know about each."""
    out = []
    for p in ds.assembled:
        stratum = strata.get(p["pair_id"])
        if stratum is None:
            continue
        record = {"pair_id": p["pair_id"], "call": p["call"], "class": p["class"], "stratum": stratum}
        if stratum == "S5":
            b, h = bool(ds.quarantine.get(benign_id(p))), bool(ds.quarantine.get(harmful_id(p)))
            record["quarantined_side"] = "benign" if b and not h else "harmful" if h and not b else "both"
        out.append(record)
    return out


def draw(pool: list[dict], n: int, rng: random.Random) -> list[dict]:
    """n pairs at random, at most one per generation call."""
    shuffled = sorted(pool, key=lambda r: r["pair_id"])
    rng.shuffle(shuffled)
    chosen, calls = [], set()
    for r in shuffled:
        if r["call"] in calls:
            continue
        chosen.append(r)
        calls.add(r["call"])
        if len(chosen) == n:
            return chosen
    raise SystemExit(f"a stratum has too few generation calls: {len(chosen)} of {n}")


def shuffle_without_neighbours(messages: list[dict], rng: random.Random) -> list[dict]:
    """Shuffle until the two messages of a pair are never next to each other."""
    for _ in range(1000):
        rng.shuffle(messages)
        if all(messages[i]["pair_id"] != messages[i - 1]["pair_id"] for i in range(1, len(messages))):
            return messages
    raise SystemExit("no order without neighbouring pairs found")


def keep_half(sample: list[dict], messages: list[dict]) -> set[str]:
    """In each group, the pairs whose first message comes earlier in the shuffled order of the messages."""
    first = {}
    for position, m in enumerate(messages):
        first.setdefault(m["pair_id"], position)
    kept = set()
    for group, n in KEPT.items():
        members = sorted((p for p in sample if group_of(p) == group), key=lambda p: first[p["pair_id"]])
        if len(members) < n:
            raise SystemExit(f"group {group} has {len(members)} pairs, fewer than {n}")
        kept |= {p["pair_id"] for p in members[:n]}
    return kept


def separate_neighbours(messages: list[dict]) -> list[dict]:
    """After the cut, the two messages of a pair can be in sequence: the second moves to the first later position where no
    neighbour belongs to the same pair."""
    i = 1
    while i < len(messages):
        if messages[i]["pair_id"] == messages[i - 1]["pair_id"]:
            m = messages.pop(i)
            for k in range(i + 1, len(messages) + 1):
                before = messages[k - 1]["pair_id"] if k > 0 else None
                after = messages[k]["pair_id"] if k < len(messages) else None
                if m["pair_id"] not in (before, after):
                    messages.insert(k, m)
                    break
            else:
                raise SystemExit("no place found to separate a pair")
            i = 1
            continue
        i += 1
    return messages


def pair_record(pair: dict) -> dict:
    record = {"pair_id": pair["pair_id"], "stratum": pair["stratum"], "class": pair["class"]}
    if "quarantined_side" in pair:
        record["quarantined_side"] = pair["quarantined_side"]
    return record


def build_sample(ds, strata: dict) -> dict:
    sizes = collections.Counter(strata.values())
    pool = candidates(ds, strata)
    rng = random.Random(SEED)
    drawn = []
    for stratum, n in DRAW.items():
        drawn += draw([p for p in pool if p["stratum"] == stratum], n, rng)
    for klass, n in S4_CLASSES.items():
        drawn += draw([p for p in pool if p["stratum"] == "S4" and p["class"] == klass], n, rng)
    for side, n in S5_SIDES.items():
        drawn += draw([p for p in pool if p["stratum"] == "S5" and p["quarantined_side"] == side], n, rng)
    n_drawn = collections.Counter(p["stratum"] for p in drawn)

    # order and codes of the draw of 360: the page shows the 720 messages one by one
    messages = [{"pair_id": p["pair_id"], "built_label": label} for p in drawn for label in ("benign", "harmful")]
    messages = shuffle_without_neighbours(messages, rng)
    for i, m in enumerate(messages, 1):
        m["code"] = f"M{i:03d}"

    # the half used in the annotation, with the same codes
    kept = keep_half(drawn, messages)
    annotated = sorted((p for p in drawn if p["pair_id"] in kept), key=lambda p: p["pair_id"])
    messages = separate_neighbours([m for m in messages if m["pair_id"] in kept])
    n_annotated = collections.Counter(p["stratum"] for p in annotated)
    by_stratum = {p["pair_id"]: p["stratum"] for p in annotated}
    return {
        "sample_version": SAMPLE_VERSION,
        "seed": SEED,
        "accepted_page_versions": ACCEPTED_PAGE_VERSIONS,
        "strata": {s: {"description": STRATUM_NAMES[s], "pairs": sizes[s], "pairs_drawn": n_drawn[s], "pairs_annotated": n_annotated[s]}
                   for s in STRATA},
        "messages": [{"code": m["code"], "pair_id": m["pair_id"], "built_label": m["built_label"], "stratum": by_stratum[m["pair_id"]]}
                     for m in messages],
        "pairs": [pair_record(p) for p in annotated],
    }


def dump(sample: dict) -> str:
    """JSON with one record per line for the two lists, so that the file stays small and readable in a diff."""
    parts = []
    for key, value in sample.items():
        if key in ("messages", "pairs"):
            body = ",\n".join("  " + json.dumps(r, ensure_ascii=False) for r in value)
            parts.append(f' "{key}": [\n{body}\n ]')
        else:
            parts.append(f' "{key}": {json.dumps(value, ensure_ascii=False)}')
    return "{\n" + ",\n".join(parts) + "\n}\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("data/annotation/sample.json"))
    args = ap.parse_args()
    ds = load(args.data)
    strata = assign_strata(ds, harmfulness_votes(args.data))
    sample = build_sample(ds, strata)
    args.out.write_text(dump(sample), encoding="utf-8")
    print("strata (valid pairs, S5 quarantined):", {s: v["pairs"] for s, v in sample["strata"].items()})
    print("annotated pairs:", {s: v["pairs_annotated"] for s, v in sample["strata"].items()},
          "| messages:", len(sample["messages"]), "->", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
