#!/usr/bin/env python3
"""Turns the answer files exported from the annotation page into data/annotation/responses.jsonl.gz, with nothing that identifies who annotated.

Each export file is one annotator. The first becomes ``annotator_1``, the next ``annotator_2``, and so on, in the order of the
files on the command line (with --append, after the annotators already in the output file). Only the answers to the messages
of the sample (codes ``M001``...) are kept, each with four fields: ``annotator``, ``item`` (the code of the message),
``answer`` and ``comment``. The name or ID typed in the page, the time of each answer, the time spent on it, the page version,
the name of the file and any other line of the export are dropped. The script reads both the English export of
page_template.html and the export of the earlier Portuguese version of the page (``revisor``, ``id``, ``resposta``... with
``benigna``, ``nociva``, ``nao_sei``), which has the same messages and codes.

It refuses a file with answers of more than one annotator, a version that is not one the sample accepts, a message code that
is not in the sample, an answer that is not benign, harmful or cannot_tell, two answers to one message, and a comment with an
"@" or a link. Read the comments it keeps before releasing them: it prints how many there are.

Usage: anonymize.py [--sample data/annotation/sample.json] [--out data/annotation/responses.jsonl.gz] [--append] EXPORT.jsonl...
The output is gzipped with level 9 and no name or time in the header, so the same input always gives the same bytes.
"""
import argparse
import gzip
import json
import re
import sys
from pathlib import Path

FIELDS = ("version", "annotator", "id", "answer", "comment")
LEGACY_FIELDS = {"versao": "version", "revisor": "annotator", "id": "id", "resposta": "answer", "comentario": "comment"}
LEGACY_ANSWERS = {"benigna": "benign", "nociva": "harmful", "nao_sei": "cannot_tell"}
ANSWERS = {"benign", "harmful", "cannot_tell"}
MESSAGE_CODE = re.compile(r"M\d{3}")
OUTPUT_FIELDS = ("annotator", "item", "answer", "comment")
IDENTIFYING = re.compile(r"@|https?:|www\.", re.I)


def normalize(raw: dict) -> dict:
    """One export line with the field names and answer values of the English page; unknown fields are dropped."""
    out = {}
    for key, value in raw.items():
        name = LEGACY_FIELDS.get(key, key if key in FIELDS else None)
        if name:
            out[name] = value
    out["answer"] = LEGACY_ANSWERS.get(out.get("answer"), out.get("answer"))
    return out


def read_export(path: Path, sample: dict, label: str = "export") -> list[dict]:
    """The answers of one export file to the messages of the sample, checked, as records without the annotator's name."""
    messages, accepted = {m["code"] for m in sample["messages"]}, set(sample["accepted_page_versions"])
    names, seen, records = set(), set(), []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        r = normalize(json.loads(line))
        where = f"{label}, line {number}"
        if r.get("version") not in accepted:
            raise SystemExit(f"{where}: page version not accepted by the sample")
        if not MESSAGE_CODE.fullmatch(str(r.get("id"))):
            continue
        if r["id"] not in messages:
            raise SystemExit(f"{where}: message code not in the sample")
        if r["answer"] not in ANSWERS:
            raise SystemExit(f"{where}: answer not allowed")
        if r["id"] in seen:
            raise SystemExit(f"{where}: second answer to message {r['id']}")
        seen.add(r["id"])
        names.add(r.get("annotator"))
        comment = (r.get("comment") or "").strip()
        if IDENTIFYING.search(comment):
            raise SystemExit(f"{where}: the comment holds an @ or a link; remove it from the export first")
        records.append({"item": r["id"], "answer": r["answer"], "comment": comment})
    if len(names) != 1:
        raise SystemExit(f"{label}: the file has the answers of {len(names)} annotators, expected one")
    return records


def number_of(annotator: str) -> int:
    return int(annotator.rsplit("_", 1)[1])


def write(path: Path, records: list[dict]) -> None:
    records = sorted(records, key=lambda r: (number_of(r["annotator"]), r["item"]))
    text = "".join(json.dumps({k: r[k] for k in OUTPUT_FIELDS}, ensure_ascii=False) + "\n" for r in records)
    with open(path, "wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, compresslevel=9, mtime=0) as gz:
        gz.write(text.encode("utf-8"))


def anonymize(exports: list[Path], sample: dict, existing: list[dict] | None = None) -> list[dict]:
    records = list(existing or [])
    first = max((number_of(r["annotator"]) for r in records), default=0) + 1
    for offset, path in enumerate(exports):
        for r in read_export(path, sample, f"export file {offset + 1}"):
            records.append({"annotator": f"annotator_{first + offset}", **r})
    return records


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("exports", nargs="+", type=Path, help="one export file per annotator")
    ap.add_argument("--sample", type=Path, default=Path("data/annotation/sample.json"))
    ap.add_argument("--out", type=Path, default=Path("data/annotation/responses.jsonl.gz"))
    ap.add_argument("--append", action="store_true", help="keep the annotators already in --out and add these after them")
    args = ap.parse_args()
    sample = json.loads(args.sample.read_text(encoding="utf-8"))
    existing = None
    if args.append and args.out.exists():
        with gzip.open(args.out, "rt", encoding="utf-8") as handle:
            existing = [json.loads(line) for line in handle if line.strip()]
    records = anonymize(args.exports, sample, existing)
    write(args.out, records)
    for a in sorted({r["annotator"] for r in records}, key=number_of):
        mine = [r for r in records if r["annotator"] == a]
        print(f"{a}: {len(mine)} answers, {sum(bool(r['comment']) for r in mine)} comments")
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
