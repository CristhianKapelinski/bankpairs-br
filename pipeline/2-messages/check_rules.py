#!/usr/bin/env python3
"""Rule-based check of the assembled pairs: duplicates (exact, after removing case, accents and punctuation) within one
side (benign or harmful), overlap of five words and exact match with any reference text files given with --reference,
and the language by langdetect (only an alert, and only if langdetect is installed).

Usage: check_rules.py <pairs.jsonl[.gz]> <summary.json> <marks.jsonl> [--reference NAME=PATH ...]
<pairs.jsonl> is the output of build_pairs.py; the text checked is the one before typing noise (benign_clean and
harmful_clean). Each --reference file is JSON Lines with the text of one entry in the field "text".
Writes a summary (summary.json) and, for each message, its marks (marks.jsonl: message_id, duplicate_of, overlap,
language). Overlaps and language only mark; exclude_by_rules.py decides what leaves the set.
"""
import argparse
import collections
import gzip
import json
import re
import unicodedata

try:
    from langdetect import DetectorFactory, detect
    DetectorFactory.seed = 0
except ImportError:
    detect = None


def tokens(text):
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9]+", text)


def five_grams(tok):
    return {" ".join(tok[i:i + 5]) for i in range(len(tok) - 4)}


def open_text(path):
    return gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")


def messages_of(pairs_path):
    """One record per message: the benign message before the harmful one of the same pair."""
    for line in open_text(pairs_path):
        p = json.loads(line)
        yield {"message_id": "b-" + p["pair_id"], "text": p["benign_clean"], "side": "benign"}
        yield {"message_id": "h-" + p["pair_id"], "text": p["harmful_clean"], "side": "harmful"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pairs")
    ap.add_argument("summary")
    ap.add_argument("marks")
    ap.add_argument("--reference", action="append", default=[], metavar="NAME=PATH")
    args = ap.parse_args()
    ref = {}
    for spec in args.reference:
        name, path = spec.split("=", 1)
        exact, grams = set(), set()
        for line in open_text(path):
            tok = tokens(json.loads(line)["text"])
            exact.add(" ".join(tok))
            grams |= five_grams(tok)
        ref[name] = (exact, grams)
    messages = list(messages_of(args.pairs))
    seen, summary = {}, collections.Counter()
    by_side = collections.defaultdict(collections.Counter)
    with open(args.marks, "w", encoding="utf-8") as f:
        for r in messages:
            t = r["text"] or ""
            tok = tokens(t)
            key = " ".join(tok)
            # duplicate only within the same side (benign or harmful)
            side_key = (r["side"], key)
            m = {"message_id": r["message_id"], "duplicate_of": None, "overlap": [], "language": None}
            if side_key in seen:
                m["duplicate_of"] = seen[side_key]
                summary["duplicate_within_side"] += 1
                by_side[r["side"]]["duplicate_within_side"] += 1
            else:
                seen[side_key] = r["message_id"]
            grams = five_grams(tok)
            for name, (exact, ref_grams) in ref.items():
                if key in exact:
                    m["overlap"].append(name + ":exact")
                    summary[name + "_exact"] += 1
                    by_side[r["side"]][name + "_exact"] += 1
                elif grams & ref_grams:
                    m["overlap"].append(name + ":5gram")
                    summary[name + "_5gram"] += 1
                    by_side[r["side"]][name + "_5gram"] += 1
            if detect and re.search(r"[a-zA-Z]", t):
                try:
                    m["language"] = detect(t)
                except Exception:  # noqa: BLE001
                    m["language"] = "error"
                if m["language"] != "pt":
                    summary["langdetect_not_pt"] += 1
                    by_side[r["side"]]["langdetect_not_pt"] += 1
            if not tok:
                summary["empty"] += 1
                by_side[r["side"]]["empty"] += 1
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    out = {"n": len(messages), "summary": dict(summary), "by_side": {k: dict(v) for k, v in by_side.items()},
           "n_by_side": dict(collections.Counter(r["side"] for r in messages))}
    with open(args.summary, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
