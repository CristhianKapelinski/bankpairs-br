#!/usr/bin/env python3
"""Final personas: the deduplicated personas minus the 300 whose ids are listed in data/generation/personas_removed.txt
(one id per line). The original filter matched two relationships by name; this version removes the same 300 personas by id.
Usage: filter_personas.py <personas.jsonl> <output.jsonl> [removed_ids.txt]
"""
import json
import pathlib
import sys

DEFAULT_LIST = pathlib.Path(__file__).resolve().parents[2] / "data" / "generation" / "personas_removed.txt"
removed_path = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_LIST
removed = {line.strip() for line in open(removed_path, encoding="utf-8") if line.strip()}
kept = out = 0
seen = set()
with open(sys.argv[2], "w", encoding="utf-8") as f:
    for line in open(sys.argv[1], encoding="utf-8"):
        persona = json.loads(line)
        if persona["id"] in removed:
            out += 1; seen.add(persona["id"]); continue
        f.write(line); kept += 1
print("personas", kept, "out", out, "listed ids not in the input", len(removed - seen))
