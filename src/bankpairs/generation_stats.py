"""The numbers of the Introduction and of Section 3.1 (topics, situations and personas), recomputed from data/generation/.

``section`` prints them in the paper's format and passes each one through the ``cell`` callable of the reproduction run,
which compares it with the printed value at its precision and returns the string to print.

The class shares are a special case. The paper gives the fixed probabilities with which each generation call draws its
class (30, 34, 16, 10 and 10%). The data hold only the calls that kept at least one pair, so what can be recomputed is
the observed share of those calls. Each class is shown as the paper's share when the observed share lies within three
standard errors of it, and as the observed share otherwise. The share of the calls that are banking questions or
problems is an observed value and is compared as such.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

from .data import CLASSES, Dataset, read_jsonl

# the call budget of the complaint triples (see pipeline/1-topics-personas-situations/build_topics.py)
CALL_BUDGET = 500
CALL_CAP = 40
BANKING_CLASSES = ("banking_question", "banking_problem", "looks_like_attack")
CLASS_NAMES = {"banking_question": "banking question", "banking_problem": "banking problem",
               "looks_like_attack": "looks like an attack", "small_talk": "small talk", "general_topics": "general topics"}

Cell = Callable[[str, "float | int | None", "float | int | None", int], str]


def _load(data_dir: Path) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    gen = Path(data_dir) / "generation"
    return tuple(list(read_jsonl(gen / f"{name}.jsonl.gz")) for name in ("topics", "complaint_triples", "personas", "situations"))  # type: ignore[return-value]


def _complaints(triples: list[dict], topics: list[dict], exp: dict, cell: Cell) -> None:
    total = sum(t["complaints"] for t in triples)
    frequent = [t for t in triples if t["complaints"] >= 100]
    covered = sum(t["complaints"] for t in frequent)
    attack = sum(t["complaints"] for t in topics if t["source"] == "complaint_triple" and t["class"] == "looks_like_attack")
    print("Introduction. Complaints against banks, lenders, card issuers and credit bureaus in the open data of the federal consumer")
    print("complaint platform, July to September 2026 (counts only; no complaint text)")
    print(f"  {cell('complaints', total, exp['complaints'], 0)} complaints, summed over the {cell('triples', len(triples), exp['triples'], 0)} "
          "distinct (subject, group, problem) triples")
    print(f"  {cell('attack complaints', attack, exp['attack_complaints'], 0)} concern charges or withdrawals the customer did not recognize or contract,"
          f" wrongful default records that followed, card cloning, fraud, theft, data leaks or unauthorized access"
          f" ({100 * attack / total:.1f}% of them; one in "
          f"{cell('one in', total / attack, exp['attack_one_in'], 0)}; at least one in twelve: {'yes' if 12 * attack >= total else 'no'})")
    print()
    print("Section 3.1. Topics from the complaint triples")
    print(f"  {cell('frequent triples', len(frequent), exp['frequent_triples'], 0)} triples have 100 or more complaints and cover "
          f"{cell('coverage', 100 * covered / total, exp['coverage_pct'], 0)}% of the complaints ({100 * covered / total:.2f}%)")
    triple_topics = [t for t in topics if t["source"] == "complaint_triple"]
    calls = [t["calls"] for t in triple_topics]
    print(f"  situation-writing calls per triple: at least {cell('calls min', min(calls), exp['calls_min'], 0)}, at most "
          f"{cell('calls max', max(calls), exp['calls_max'], 0)}; {cell('topics at cap', sum(c == CALL_CAP for c in calls), exp['topics_at_cap'], 0)} "
          f"topic reaches the cap ({cell('topics at floor', sum(c == 1 for c in calls), exp['topics_at_floor'], 0)} sit at one call)")
    ranked = sorted((t["complaints"] for t in frequent), reverse=True)
    print("  before the cap the formula gives the two largest topics " + " and ".join(str(round(CALL_BUDGET * v / covered)) for v in ranked[:2]) + " calls")
    by_key = {(t["subject"], t["group"], t["problem"]): t["complaints"] for t in triples}
    follows = sum(1 for t in triple_topics
                  if by_key.get((t["subject"], t["group"], t["problem"])) == t["complaints"]
                  and t["calls"] == max(1, min(CALL_CAP, round(CALL_BUDGET * t["complaints"] / covered))))
    print(f"  {cell('calls follow the rule', follows, exp['frequent_triples'], 0)} of the {len(triple_topics)} topics have the complaint count of their triple "
          f"and max(1, min({CALL_CAP}, round({CALL_BUDGET} x count / total of the frequent triples))) calls")
    print()


def _intents_and_lists(topics: list[dict], exp: dict, cell: Cell) -> None:
    n = {s: sum(t["source"] == s for t in topics) for s in ("banking77", "minds14", "small_talk_list", "general_topics_list")}
    print("Section 3.1. Topics from public intent lists and from short topic lists")
    print(f"  {cell('banking77', n['banking77'], exp['banking77_intents'], 0)} intents of BANKING77 and "
          f"{cell('minds14', n['minds14'], exp['minds14_intents'], 0)} of MINDS-14; "
          f"{cell('small talk topics', n['small_talk_list'], exp['small_talk_topics'], 0)} topics of small talk and "
          f"{cell('general topics', n['general_topics_list'], exp['general_topics'], 0)} general ones")
    print()


def _class_shares(ds: Dataset, exp: dict, cell: Cell) -> None:
    call_class: dict[str, str] = {}
    for p in ds.assembled:
        call_class.setdefault(p["call"], p["class"])
    n = len(call_class)
    print(f"Section 3.1. Share of the generation calls by class (observed over the {n:,} calls that kept at least one assembled pair)")
    if not n:
        print("  no calls")
        print()
        return
    shown = []
    for c in CLASSES:
        observed = 100 * sum(v == c for v in call_class.values()) / n
        quota = exp["class_quota_pct"][c]
        q = quota / 100
        within = abs(observed - quota) <= 3 * 100 * math.sqrt(q * (1 - q) / n)
        shown.append(f"{CLASS_NAMES[c]} {cell(f'share {c}', quota if within else round(observed, 1), quota, 0)}% (observed {observed:.1f}%)")
    print("  " + "; ".join(shown))
    banking = 100 * sum(v in ("banking_question", "banking_problem") for v in call_class.values()) / n
    print(f"  banking questions and problems are {cell('banking share', banking, exp['banking_call_share_pct'], 0)}% of the calls ({banking:.1f}%)")
    print()


def _situations_and_personas(ds: Dataset, situations: list[dict], personas: list[dict], exp: dict, cell: Cell) -> None:
    by_class = {c: sum(s["class"] == c for s in situations) for c in CLASSES}
    print("Section 3.1. Situations and personas")
    print(f"  {cell('situations', len(situations), exp['situations'], 0)} situations (" +
          ", ".join(f"{by_class[c]:,} {CLASS_NAMES[c]}" for c in CLASSES) + ")")
    exceptions = sum(s["rewritten"] != (s["class"] in ("banking_question", "banking_problem", "looks_like_attack")) for s in situations)
    print(f"  {sum(s['rewritten'] for s in situations):,} banking situations were rewritten in the first person, the others were written that way"
          f" (exceptions to this split: {cell('rewrite exceptions', exceptions, exp['rewrite_exceptions'], 0)})")
    seeds = {p["seed"] for p in personas}
    circumstances = {p["life_circumstance"] for p in personas}
    relationships = len(seeds) / len(circumstances) if circumstances else 0
    print(f"  {cell('personas', len(personas), exp['personas'], 0)} personas from {cell('seeds', len(seeds), exp['seeds'], 0)} seeds: "
          f"{cell('relationships', relationships, exp['relationships'], 0)} relationships with the bank x "
          f"{cell('circumstances', len(circumstances), exp['circumstances'], 0)} life circumstances; "
          f"{sum(p['origin'] == 'seed' for p in personas):,} written for a seed and {sum(p['origin'] == 'expansion' for p in personas):,} by expansion")
    persona_ids = {p["id"] for p in personas}
    situation_class = {s["id"]: s["class"] for s in situations}
    pairs = ds.assembled
    missing_p = len({p["persona_id"] for p in pairs} - persona_ids)
    missing_s = len({p["situation_id"] for p in pairs} - set(situation_class))
    mismatch = sum(situation_class.get(p["situation_id"]) != p["class"] for p in pairs)
    print(f"  pairs refer to {len({p['persona_id'] for p in pairs}):,} personas and {len({p['situation_id'] for p in pairs}):,} situations; "
          f"missing from the files: {cell('missing personas', missing_p, exp['missing_persona_ids'], 0)} personas, "
          f"{cell('missing situations', missing_s, exp['missing_situation_ids'], 0)} situations; pairs whose class differs from their "
          f"situation's: {cell('class mismatches', mismatch, exp['class_mismatches'], 0)}")
    print()


def section(ds: Dataset, data_dir: Path, exp: dict, cell: Cell) -> None:
    """Print the numbers of the Introduction and of Section 3.1 recomputed from ``data_dir/generation``.

    ``exp`` holds the expected values (expected/generation_stats.json) and ``cell(label, value, expected, digits)``
    compares a recomputed value with the printed one and returns the string to print.
    """
    topics, triples, personas, situations = _load(data_dir)
    _complaints(triples, topics, exp, cell)
    _intents_and_lists(topics, exp, cell)
    _class_shares(ds, exp, cell)
    _situations_and_personas(ds, situations, personas, exp, cell)
