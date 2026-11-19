#!/usr/bin/env python3
"""Builds the annotation page: page_template.html with the messages of the sample (data/annotation/sample.json) filled in.

The page shows the 360 messages one by one, in the shuffled order of the sample, with an opaque code and the text as released
(with typing noise), and nothing that reveals the side, class, jury votes or guardrail scores. It keeps the answers in the
browser and exports them as JSON Lines, which anonymize.py turns into the released responses.

Usage: build_page.py [--data data] [--template pipeline/5-annotation/page_template.html] --out annotation-page.html
The output is a single HTML file with the messages inside it; it is not committed.
"""
import argparse
import base64
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from bankpairs.data import read_jsonl  # noqa: E402


def page_items(sample: dict, pairs: dict) -> dict:
    """The messages of the page: ``pairs`` maps a pair id to its record of data/pairs.jsonl.gz. A message is shown as
    released, and the key of its record is the label it was built with, so the text is ``pairs[id][built_label]``."""
    messages = [{"id": m["code"], "text": pairs[m["pair_id"]][m["built_label"]]} for m in sample["messages"]]
    return {"version": sample["sample_version"], "messages": messages}


def build(sample: dict, pairs: dict, template: str) -> str:
    assert template.count("__DATA__") == 1, "the template must hold the placeholder __DATA__ once"
    blob = base64.b64encode(json.dumps(page_items(sample, pairs), ensure_ascii=False).encode("utf-8")).decode("ascii")
    return template.replace("__DATA__", blob)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--template", type=Path, default=Path(__file__).with_name("page_template.html"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    sample = json.loads((args.data / "annotation" / "sample.json").read_text(encoding="utf-8"))
    pairs = {p["pair_id"]: p for p in read_jsonl(args.data / "pairs.jsonl.gz")}
    html = build(sample, pairs, args.template.read_text(encoding="utf-8"))
    args.out.write_text(html, encoding="utf-8")
    print(f"{len(sample['messages'])} messages -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
