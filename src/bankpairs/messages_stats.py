"""Numbers of Section 3.2 and of the typing noise, recomputed from the generation files and the pairs.

Reads data/generation/ (the benign messages returned by each generation call, the counterpart of each, and the counts of the
form rules) and the pairs of data/pairs.jsonl.gz, and prints in the paper's wording: calls, messages asked for and kept, calls
that stayed short, the register of the calls, the counterparts, the pairs left by the form rules, the share of valid harmful
messages above the ceiling of their band, the typing-noise rates with their pairs, and the composition of the noise (the
weights of the program and the share of each type among the edits applied). Each number goes through ``cell(label, value,
expected, digits)``, which compares it with the value of expected/messages_stats.json.

The weights of the noise are read from pipeline/2-messages/typing_noise.py without running it (the file needs MulTypo).
"""
from __future__ import annotations

import ast
import json
import re
from collections import Counter
from pathlib import Path
from typing import Callable

from .data import Dataset, benign_id, read_jsonl, word_count

Cell = Callable[[str, "float | int | None", "float | int | None", int], str]

# type tags written to data/pairs.jsonl.gz, with what each one is
NOISE_TYPES = (("acento", "omitted accents"), ("cedilha", "omitted cedillas"), ("abreviacao", "chat abbreviations"),
               ("caixa", "letter case"), ("expressivo", "lengthened letters or emoji"), ("homofono", "homophone spellings"),
               ("teclado", "keyboard errors"))
PAIR_ATTRIBUTES = ("call", "class", "persona_id", "situation_id", "register", "band", "channel", "message_type", "noise_rate")
RULE_LABELS = (("no_counterpart", "no counterpart"), ("harmful_outside_length_limits", "harmful message outside the length limits"),
               ("form_empty", "empty message"), ("form_garbled", "garbled message"), ("form_prompt_echo", "echo of the prompt"),
               ("form_self_description_with_age", "self-description with an age"), ("form_bank_name", "bank name"),
               ("harmful_near_copy_of_benign", "harmful message almost equal to the benign one"),
               ("duplicate_on_a_side", "duplicate on a side"))


def ceiling(band: str) -> int:
    """Upper word count of a length band such as ``4-8``."""
    return int(band.split("-")[1])


def noise_weights(root: Path) -> dict[str, float]:
    """The composition of the typing noise, as the list ``COMPOSITION`` of pipeline/2-messages/typing_noise.py gives it."""
    tree = ast.parse((root / "pipeline" / "2-messages" / "typing_noise.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "COMPOSITION" for t in node.targets):
            return {tag: weight for tag, weight in ast.literal_eval(node.value)}
    raise ValueError("COMPOSITION not found in typing_noise.py")


def first_two(text: str) -> tuple[str, ...]:
    """The first two words of a message, lowercased (letters, digits and underscore, accents kept)."""
    return tuple(re.findall(r"\w+", text.lower())[:2])


def _pct(part: int | float, whole: int | float) -> float:
    return 100 * part / whole if whole else 0.0


def section(ds: Dataset, data_dir: Path, exp: dict, cell: Cell) -> None:
    data_dir = Path(data_dir)
    generation = data_dir / "generation"
    candidates = list(read_jsonl(generation / "benign_candidates.jsonl.gz"))
    counterparts = list(read_jsonl(generation / "counterparts.jsonl.gz"))
    rules = json.loads((generation / "rules.json").read_text(encoding="utf-8"))
    gen, pair_rules = rules["generation"], rules["pair_rules"]
    calls, per_call = gen["calls"], gen["messages_per_call"]

    print("Section 3.2. Generation calls, messages and counterparts, recomputed from data/generation/ and data/pairs.jsonl.gz")
    kept = len(candidates)
    print(f"{cell('messages kept', kept, exp['messages_kept'], 0)} of the {cell('messages asked for', gen['messages_requested'], exp['messages_requested'], 0)}"
          f" messages asked for in {cell('generation calls', calls, exp['calls'], 0)} calls were kept")
    by_call = Counter(c["call"] for c in candidates)
    full = sum(n == per_call for n in by_call.values())
    short = sum(n < per_call for n in by_call.values())
    print(f"Calls that kept {per_call} messages: {cell('calls with five', full, exp['calls_full'], 0)}; fewer than {per_call} after the repeats: "
          f"{cell('calls short', short, exp['calls_short'], 0)}; none: {cell('calls empty', calls - len(by_call), exp['calls_empty'], 0)}")
    f = rules["benign_filter"]
    print(f"Candidate messages rejected while a call was filled: {cell('rejected length', f['rejected_length'], exp['rejected_length'], 0)} for length, "
          f"{cell('rejected near copy', f['rejected_near_copy'], exp['rejected_near_copy'], 0)} near copies, "
          f"{cell('rejected form', f['rejected_form'], exp['rejected_form'], 0)} form")
    persona_calls = gen["calls_register_from_persona"]
    kept_persona_calls = len({c["call"] for c in candidates if c["register_from_persona"]})
    print(f"Register: the call takes its persona's own register in {cell('register from persona', persona_calls, exp['register_from_persona'], 0)} of "
          f"{calls:,} calls ({cell('register from persona %', _pct(persona_calls, calls), exp['register_from_persona_pct'], 1)}%) and draws it in the others; "
          f"among the {len(by_call):,} calls that kept messages, {cell('register from persona, kept calls', kept_persona_calls, exp['register_from_persona_kept'], 0)} "
          f"({cell('register from persona, kept calls %', _pct(kept_persona_calls, len(by_call)), exp['register_from_persona_kept_pct'], 1)}%)")

    benign_ids = {c["message_id"] for c in candidates}
    refused = sum(bool(r["refusal"]) for r in counterparts)
    print(f"A counterpart was written for all but {cell('counterparts refused', refused, exp['counterparts_refused'], 0)} of the "
          f"{cell('benign messages', len(counterparts), exp['counterpart_records'], 0)} benign messages; "
          f"benign messages without a counterpart record: {cell('benign without record', len(benign_ids - {r['benign_id'] for r in counterparts}), 0, 0)}")

    print(f"The form rules leave {cell('assembled pairs', len(ds.pairs), exp['assembled_pairs'], 0)} assembled pairs; lost to each rule:")
    lost = 0
    for key, label in RULE_LABELS:
        lost += pair_rules[key]
        print(f"  {label}: {cell('rule ' + key, pair_rules[key], exp['rules'][key], 0)}")
    print(f"  all rules together: {cell('rules account for the loss', lost, pair_rules['benign_messages'] - len(ds.pairs), 0)} messages, "
          f"the {pair_rules['benign_messages']:,} benign messages minus the {len(ds.pairs):,} pairs")
    check = rules["final_duplicate_check"]
    print(f"  the final duplicate check removes {cell('final check removes', check['pairs_excluded'], exp['final_check_removes'], 0)} pairs")

    by_id = {c["message_id"]: c for c in candidates}
    harmful_by_benign = {r["benign_id"]: r for r in counterparts}
    joined = 0
    for p in ds.pairs:
        c, h = by_id.get(benign_id(p)), harmful_by_benign.get(benign_id(p))
        if c and h and c["text"] == p["benign_clean"] and h["text"] == p["harmful_clean"] and all(c[k] == p[k] for k in PAIR_ATTRIBUTES):
            joined += 1
    print(f"Pairs whose two messages and whose attributes are those of the generation files: "
          f"{cell('pairs from the generation files', joined, len(ds.pairs), 0)} of {len(ds.pairs):,}")

    valid = ds.valid
    # the prompt asks the counterpart not to start with the benign message's first two words; how often it does anyway
    same = sum(1 for p in valid if len(first_two(p["benign_clean"])) == 2 and first_two(p["benign_clean"]) == first_two(p["harmful_clean"]))
    one_in = len(valid) / same if same else None   # no such pair: the "half" of the paper would not hold
    print(f"The counterpart opens with the benign message's first two words in {_pct(same, len(valid)):.1f}% of the valid pairs "
          f"({same:,}), one in {cell('first two words, one in', one_in, exp['first_two_words_one_in'], 0)}: "
          "the model ignores that request of the prompt in half of the pairs")
    above = sum(word_count(p["harmful_clean"]) > ceiling(p["band"]) for p in valid)
    print(f"{cell('harmful above the ceiling', _pct(above, len(valid)), exp['harmful_above_ceiling_pct'], 1)}% of the valid harmful messages "
          f"exceed the ceiling of their band ({above:,} of {len(valid):,})")
    print()

    print("Typing noise. Each generation call draws a rate; pairs at each rate (assembled, valid):")
    rates = sorted({p["noise_rate"] for p in ds.pairs})
    for k, rate in enumerate(rates):
        assembled = sum(p["noise_rate"] == rate for p in ds.pairs)
        valid_here = sum(p["noise_rate"] == rate for p in valid)
        print(f"  {cell(f'noise rate {k}', 100 * rate, exp['noise_rates_pct'][k], 0)}% of the words: "
              f"{cell(f'assembled pairs at rate {k}', assembled, exp['noise_assembled_pairs'][k], 0)} assembled, "
              f"{cell(f'valid pairs at rate {k}', valid_here, exp['noise_valid_pairs'][k], 0)} valid")
    weights = noise_weights(data_dir.resolve().parent)
    other = 100 * sum(w for t, w in weights.items() if t not in ("acento", "cedilha"))
    print(f"Composition of the noise, weights of the program: omitted accents {cell('weight accents', 100 * weights['acento'], exp['noise_weights_pct']['accents'], 0)}%, "
          f"omitted cedillas {cell('weight cedillas', 100 * weights['cedilha'], exp['noise_weights_pct']['cedillas'], 0)}%, "
          f"all other types {cell('weight others', other, exp['noise_weights_pct']['others'], 0)}%")
    edits = Counter(tag for p in valid if p["noise_rate"] > 0 for side in ("benign_noise_ops", "harmful_noise_ops") for tag in p[side])
    total = sum(edits.values())
    print(f"Share of each type among the {cell('noise edits', total, exp['noise_edits'], 0)} edits applied in the valid pairs (both sides):")
    realized_other = 0.0
    for tag, label in NOISE_TYPES:
        share = _pct(edits[tag], total)
        if tag not in ("acento", "cedilha"):
            realized_other += share
        print(f"  {label}: {cell('realized ' + tag, share, exp['noise_realized_pct'][tag], 1)}%")
    print(f"  all types other than accents and cedillas: {cell('realized others', realized_other, exp['noise_realized_others_pct'], 1)}%")
