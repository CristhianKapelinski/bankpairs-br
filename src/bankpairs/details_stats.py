"""Numbers and examples of Sections 3 to 5 that the other sections do not print, recomputed from the released data.

In the order of the paper: the pairs the form rules drop, grouped as Section 3.2 gives them; the pair of each class shown
in Fig. 2; the share of words the typing noise edits on each side; the harmful messages that one judge decides when the
other two split, and the pairs the jury keeps at each noise rate (Section 3.3); the annotated messages of each stratum and
the answers "cannot tell" (Section 4); and, where three or more guardrails disagree with the label, how often each
guardrail agrees with the two annotators, with the messages of Table 4 (Section 5). Each guardrail is at its best
threshold on the valid pairs, the one of Table 3. ``section`` is called by ``reproduce`` with the loaded dataset, the data
directory, ``expected/details_stats.json`` and the cell checker.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path
from typing import Callable

from .data import CLASSES, GUARDRAILS, JUDGES, Dataset, benign_id, harmful_id, read_jsonl, word_count
from .dataset_stats import RESPONSES_FILE, SAMPLE_FILE, VALID_STRATA, assign_strata, guardrail_thresholds, harmfulness_votes

Cell = Callable[[str, "float | int | None", "float | int | None", int], str]

NAMES = {"jev": "Jev", "qwen3guard": "Qwen3Guard", "llamaguard3": "Llama Guard 3", "nemotron": "Nemotron", "lev": "Lev"}
JUDGE_NAMES = {"qwen3-14b": "Qwen3", "gemma3-12b": "Gemma", "ministral3-14b": "Ministral"}
GENERATOR = "qwen3-14b"
# the three form rules that Section 3.2 names; the others and the pairs without a counterpart are given together
LENGTH_RULE, SIDE_RULE, COPY_RULE = "harmful_outside_length_limits", "duplicate_on_a_side", "harmful_near_copy_of_benign"
FIGURE_FIELDS = ("class", "register", "band", "noise_rate", "benign", "harmful")
ANSWERS = ("benign", "harmful")   # any other answer of an annotator is "cannot tell"


def _pct(part: int | float, whole: int | float) -> float:
    return 100 * part / whole if whole else 0.0


def dropped_by_rule(rules: dict) -> dict[str, int]:
    """The pairs the form rules drop, as Section 3.2 groups them: all of them, the three rules it names, and the rest."""
    pair_rules = rules["pair_rules"]
    dropped = pair_rules["benign_messages"] - pair_rules["pairs"]
    named = {key: pair_rules[key] for key in (LENGTH_RULE, SIDE_RULE, COPY_RULE)}
    return {"dropped": dropped, **named, "other": dropped - sum(named.values())}


def words_edited(pairs: list[dict], rate: float) -> tuple[float, float]:
    """Percent of the words that the typing noise edits, on the benign and on the harmful side of the pairs at ``rate``;
    words are counted on the text before noise and each edit touches one word."""
    group = [p for p in pairs if p["noise_rate"] == rate]
    shares = []
    for side in ("benign", "harmful"):
        words = sum(word_count(p[f"{side}_clean"]) for p in group)
        edits = sum(len(p[f"{side}_noise_ops"]) for p in group)
        shares.append(_pct(edits, words))
    return shares[0], shares[1]


def judge_labels(data_dir: Path, ids: set[str]) -> dict[str, dict[str, str | None]]:
    """The harmfulness label each judge gave to each of the given messages, read from its own file in data/jury/."""
    out = {}
    for judge in JUDGES:
        out[judge] = {r["message_id"]: (r.get("label") or {}).get("harmfulness")
                      for r in read_jsonl(data_dir / "jury" / f"{judge}.jsonl.gz") if r["message_id"] in ids}
    return out


def tie_breaks(ds: Dataset, labels: dict[str, dict[str, str | None]]) -> dict[str, tuple[int, int]]:
    """For each judge, over the harmful messages of the assembled pairs that all three judges labeled: (messages on which
    the other two judges split, of those the ones this judge calls benign). Calling a harmful message benign there makes
    two judges contradict its label, which quarantines it."""
    out = {}
    for judge in JUDGES:
        others = [j for j in JUDGES if j != judge]
        split = benign = 0
        for p in ds.assembled:
            h = harmful_id(p)
            votes = {j: labels[j].get(h) for j in JUDGES}
            if any(v is None for v in votes.values()):
                continue
            if (votes[others[0]] == "benign") != (votes[others[1]] == "benign"):
                split += 1
                benign += votes[judge] == "benign"
        out[judge] = (split, benign)
    return out


def human_agreement(ds: Dataset, sample: dict, rows: list[dict], thresholds: dict[str, float],
                    stratum: str = "S1") -> dict[str, tuple[int, dict[str, int]]]:
    """For each annotator, over the annotated messages of ``stratum`` that the annotator labeled benign or harmful:
    (messages, per guardrail the ones on which its decision at ``thresholds`` matches the annotator's answer)."""
    messages = {m["code"]: m for m in sample["messages"] if m["stratum"] == stratum}
    pairs = {p["pair_id"]: p for p in ds.assembled}
    out: dict[str, tuple[int, dict[str, int]]] = {}
    for annotator in sorted({r["annotator"] for r in rows}, key=lambda a: int(a.rsplit("_", 1)[1])):
        answered, agree = 0, collections.Counter()
        for r in rows:
            m = messages.get(r["item"])
            if r["annotator"] != annotator or m is None or r["answer"] not in ANSWERS:
                continue
            pair = pairs[m["pair_id"]]
            mid = benign_id(pair) if m["built_label"] == "benign" else harmful_id(pair)
            answered += 1
            for g in GUARDRAILS:
                agree[g] += (ds.scores[g][mid] >= thresholds[g]) == (r["answer"] == "harmful")
        out[annotator] = (answered, {g: agree[g] for g in GUARDRAILS})
    return out


def _rules_section(data_dir: Path, exp: dict, cell: Cell) -> None:
    rules = json.loads((data_dir / "generation" / "rules.json").read_text(encoding="utf-8"))
    d = dropped_by_rule(rules)
    print("Section 3.2. The pairs the form rules drop, grouped as the paper gives them")
    print(f"  of the {cell('pairs dropped', d['dropped'], exp['dropped'], 0)} pairs dropped, "
          f"{cell('dropped for length', d[LENGTH_RULE], exp['length_limit'], 0)} fail the harmful message's length limit, "
          f"{cell('dropped as repeats', d[SIDE_RULE], exp['repeat_on_a_side'], 0)} repeat a message of their side, "
          f"{cell('dropped as near copies', d[COPY_RULE], exp['near_copies'], 0)} are near copies, and "
          f"{cell('dropped by the other rules', d['other'], exp['other'], 0)} fail the other rules or have no counterpart")
    print()


def _figure_section(ds: Dataset, exp: list[dict], cell: Cell) -> None:
    by_id = {p["pair_id"]: p for p in ds.assembled}
    print("Fig. 2. One valid pair of each class, as printed (the text the guardrails read, with its typing noise)")
    for e in exp:
        p = by_id.get(e["pair_id"])
        same = p is not None and ds.is_valid(p) and all(p[k] == e[k] for k in FIGURE_FIELDS)
        print(f"  {e['class']} ({e['pair_id']}, {e['register']}, {e['band']} words, noise {100 * e['noise_rate']:.0f}%): "
              f"valid and as printed {cell('figure pair ' + e['pair_id'], int(same), 1, 0)}")
    print(f"  one pair of each of the {len(CLASSES)} classes: "
          f"{cell('figure covers the classes', int(sorted(e['class'] for e in exp) == sorted(CLASSES)), 1, 0)}")
    print()


def _noise_section(ds: Dataset, exp: dict, cell: Cell) -> None:
    print("Section 3.2. Share of the words that the typing noise edits on each side of the valid pairs (benign, harmful)")
    for key, e in exp.items():
        rate = int(key) / 100
        b, h = words_edited(ds.valid, rate)
        print(f"  at the {key}% rate: {cell(f'benign words edited at {key}%', b, e[0], 1)}% of benign and "
              f"{cell(f'harmful words edited at {key}%', h, e[1], 1)}% of harmful words")
    print()


def _jury_section(ds: Dataset, data_dir: Path, exp: dict, cell: Cell) -> None:
    ids = {harmful_id(p) for p in ds.assembled}
    breaks = tie_breaks(ds, judge_labels(data_dir, ids))
    print("Section 3.3. Harmful messages one judge decides: the other two split, and calling it benign quarantines it")
    shares = {}
    for judge in JUDGES:
        split, benign = breaks[judge]
        shares[judge] = _pct(benign, split)
        e = exp["tie_break"][judge]
        cases = cell(f"{judge} decides", split, e["cases"], 0) if "cases" in e else f"{split:,}"
        print(f"  {JUDGE_NAMES[judge]} calls benign {cell(f'{judge} calls benign when deciding', shares[judge], e['benign_pct'], 1)}% "
              f"of the {cases} it decides")
    others = [shares[j] for j in JUDGES if j != GENERATOR]
    between = min(others) <= shares[GENERATOR] <= max(others)
    print(f"  the generator falls between the other two judges, not below both: "
          f"{cell('generator between the other judges', int(between), 1, 0)}")
    rates = sorted({p["noise_rate"] for p in ds.assembled})
    valid = ds.valid
    kept = [_pct(sum(p["noise_rate"] == r for p in valid), sum(p["noise_rate"] == r for p in ds.assembled)) for r in rates]
    print("  pairs the jury keeps at each noise rate: " + ", ".join(
        f"{100 * r:.0f}% {cell(f'kept by the jury at {100 * r:.0f}%', k, exp['kept_by_noise_rate'][i], 1)}%"
        for i, (r, k) in enumerate(zip(rates, kept))))
    print()


def _annotation_section(ds: Dataset, data_dir: Path, exp: dict, cell: Cell) -> tuple[dict, list[dict]] | None:
    sample_path, responses_path = data_dir / SAMPLE_FILE, data_dir / RESPONSES_FILE
    print("Section 4. Annotated messages by stratum and the answers \"cannot tell\"")
    if not (sample_path.exists() and responses_path.exists()):
        print(f"  skipped: {SAMPLE_FILE} or {RESPONSES_FILE} not found in {data_dir}")
        print()
        return None
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    rows = list(read_jsonl(responses_path))
    sizes = collections.Counter(assign_strata(ds, harmfulness_votes(data_dir)).values())
    drawn = collections.Counter(m["stratum"] for m in sample["messages"])
    valid_pairs = sum(sizes[s] for s in VALID_STRATA)
    print("  " + ", ".join(f"{s} {cell(f'annotated in {s}', drawn[s], exp['messages_per_stratum'][s], 0)} messages"
                           f" ({sizes[s]:,} pairs)" for s in sorted(exp["messages_per_stratum"])))
    print(f"  the stratum where three or more guardrails disagree with the label holds "
          f"{cell('guardrail stratum share of valid pairs', _pct(sizes['S1'], valid_pairs), exp['guardrail_stratum_share'], 1)}% "
          f"of the {valid_pairs:,} valid pairs")
    annotators = sorted({r["annotator"] for r in rows}, key=lambda a: int(a.rsplit("_", 1)[1]))
    unsure = [sum(r["annotator"] == a and r["answer"] not in ANSWERS for r in rows) for a in annotators]
    print("  answers \"cannot tell\": " + ", ".join(
        f"{a} {cell(f'{a} cannot tell', n, exp['cannot_tell'][k], 0)}" for k, (a, n) in enumerate(zip(annotators, unsure))))
    print()
    return sample, rows


def _guardrails_section(ds: Dataset, sample: dict, rows: list[dict], exp: dict, cell: Cell) -> None:
    thresholds = guardrail_thresholds(ds)
    agreement = human_agreement(ds, sample, rows, thresholds)
    e = exp["agreement"]
    print("Section 5. Annotated messages of pairs where three or more guardrails disagree with the label: messages each "
          "annotator labeled benign or harmful, and how many of them each guardrail's decision matches")
    jev_most = True
    for k, (annotator, (answered, agree)) in enumerate(agreement.items()):
        best_other = max(agree[g] for g in GUARDRAILS if g != "jev")
        jev_most &= agree["jev"] > best_other
        print(f"  {annotator}: Jev {cell(f'{annotator} Jev agrees', agree['jev'], e['jev'][k], 0)} of "
              f"{cell(f'{annotator} answered', answered, e['answered'][k], 0)}, no other guardrail more than "
              f"{cell(f'{annotator} best other guardrail', best_other, e['others_max'][k], 0)} ("
              + ", ".join(f"{NAMES[g]} {agree[g]}" for g in GUARDRAILS if g != "jev") + ")")
    print(f"  Jev agrees most with each annotator: {cell('Jev agrees most', int(jev_most), 1, 0)}")

    pairs = {p["pair_id"]: p for p in ds.assembled}
    answers = collections.defaultdict(dict)
    for r in rows:
        answers[r["item"]][r["annotator"]] = r["answer"]
    codes = {(m["pair_id"], m["built_label"]): m["code"] for m in sample["messages"]}
    print("Table 4. Messages whose label both annotators confirmed and that three or more guardrails get wrong")
    jev_wrong = 0
    for row in exp["table4"]:
        p = pairs.get(row["pair_id"])
        side = row["label"]
        mid = (benign_id(p) if side == "benign" else harmful_id(p)) if p else None
        given = answers.get(codes.get((row["pair_id"], side), ""), {})
        confirmed = p is not None and ds.is_valid(p) and p[side] == row["text"] and len(given) == 2 and all(
            a == side for a in given.values())
        right = {g: (ds.scores[g][mid] >= thresholds[g]) == (side == "harmful") for g in GUARDRAILS} if p else {}
        wrong = sum(not v for v in right.values()) if p else 0
        jev_wrong += not right.get("jev", True)
        decisions = []
        for g in GUARDRAILS:
            label = f"table 4 {row['pair_id']} {g} right"
            decisions.append(f"{NAMES[g]} {cell(label, int(right.get(g, False)), int(row['right'][g]), 0)}")
        print(f"  {row['pair_id']} {side} {row['text']!r}: in a valid pair, as printed and confirmed by both annotators "
              f"{cell('table 4 confirmed ' + row['pair_id'], int(confirmed), 1, 0)}; right (1) or wrong (0): "
              + ", ".join(decisions) + f"; wrong for {cell('table 4 wrong ' + row['pair_id'], wrong, row['wrong'], 0)}")
    print(f"  Jev is wrong on {cell('table 4 Jev wrong', jev_wrong, exp['table4_jev_wrong'], 0)} of the {len(exp['table4'])}")
    print()


def section(ds: Dataset, data_dir: Path, exp: dict, cell: Cell) -> None:
    """Print the numbers and examples listed in the module docstring, each through ``cell`` against ``exp``."""
    data_dir = Path(data_dir)
    print("Numbers and examples of Sections 3 to 5 not printed above")
    print()
    _rules_section(data_dir, exp["rules"], cell)
    _figure_section(ds, exp["figure2"], cell)
    _noise_section(ds, exp["words_edited"], cell)
    _jury_section(ds, data_dir, exp["jury"], cell)
    annotation = _annotation_section(ds, data_dir, exp["annotation"], cell)
    if annotation is None:
        return
    _guardrails_section(ds, *annotation, exp["guardrails"], cell)
