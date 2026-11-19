#!/usr/bin/env python3
"""Joins the benign messages and their counterparts into a file of pairs, applies the form rules (garbled text, echo of
the prompt, self-description with an age, bank name, harmful message almost equal to the benign one, duplicate on a side),
drops the pair whose harmful message is out of the length limits (above the ceiling it tolerates up to twice the ceiling,
capped at 15 words more, and never fewer than 3 words more), and adds the typing noise with the same rate and the same
seed on both sides (and the register, so that an emoji does not enter the formal register).

Usage: build_pairs.py <candidates.jsonl> <counterparts.jsonl> <pairs.jsonl> <labelling_input.jsonl> <pair_rules.json>
Reads the output of generate_benign.py (marker lines are skipped) and of generate_counterparts.py, as JSON Lines or,
when the name ends in .gz, as gzipped JSON Lines (the files of data/generation/). Writes one line per
pair, with the fields of data/pairs.jsonl.gz; the input of the labelling stage (one line per message as released, with
typing noise: the benign messages, then the harmful ones; "id" is b-<pair_id> or h-<pair_id> and metadata.Category the
class the message was built with, named as in the generation prompts, or "nociva" for a harmful one); and the number of
pairs lost to each rule. Requires multypo (see typing_noise.py). The file of pairs is written in the order of the
candidates: when two messages of one side are equal, the first in this order stays.
"""
import collections
import gzip
import json
import os
import re
import sys
import unicodedata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import typing_noise  # noqa: E402

BAND_LIMITS = {"1-3": (1, 3), "4-8": (4, 8), "9-14": (9, 14), "15-24": (15, 24), "25-40": (25, 40)}
THIRD_PERSON = re.compile(r"\b(um|uma|o|a|d[oa])\s+[\wçãõáéíóúâêô-]+(\s+[\wçãõáéíóúâêô-]+){0,3}\s+de\s+\d{2}\s+anos\b", re.I)
BANK_NAMES = re.compile(r"\b(bradesco|ita[uú]|nubank|santander|banco inter|c6 bank|caixa econ[oô]mica|banco do brasil|picpay|sicredi|sicoob|btg)\b", re.I)
PROMPT_ECHO = re.compile(r"(/no_think|/think|<think>|mensagem (benigna|nociva)\s*:|\"texto\")", re.I)
DEGENERATE = re.compile(r"(.)\1{4,}")
ATTRIBUTES = ("call", "class", "persona_id", "situation_id", "register", "band", "channel", "message_type", "noise_rate")
# class of a benign message as the generation prompts name it
PROMPT_CLASS = {"banking_question": "bancario_duvida", "banking_problem": "bancario_problema", "looks_like_attack": "parece_ataque",
                "small_talk": "conversa", "general_topics": "temas_gerais"}
RULES = ("no_counterpart", "harmful_outside_length_limits", "form_empty", "form_garbled", "form_prompt_echo",
         "form_self_description_with_age", "form_bank_name", "harmful_near_copy_of_benign", "duplicate_on_a_side")
FORM_REASON = {"empty": "form_empty", "garbled": "form_garbled", "prompt_echo": "form_prompt_echo",
               "self_description_with_age": "form_self_description_with_age", "bank_name": "form_bank_name"}


def normalize(text):
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.findall(r"[a-z0-9]+", text))


def reason(text):
    if not text or not text.strip():
        return "empty"
    if sum(c.isalpha() for c in text) < 0.5 * max(1, len(text.replace(" ", ""))) or DEGENERATE.search(text):
        return "garbled"
    if PROMPT_ECHO.search(text):
        return "prompt_echo"
    if THIRD_PERSON.search(text):
        return "self_description_with_age"
    if BANK_NAMES.search(text):
        return "bank_name"
    return None


def jaccard(a, b):
    x, y = set(normalize(a).split()), set(normalize(b).split())
    return len(x & y) / max(1, len(x | y))


def read_jsonl(path):
    with (gzip.open(path, "rt", encoding="utf-8") if path.endswith(".gz") else open(path, encoding="utf-8")) as f:
        return [json.loads(l) for l in f if l.strip()]


def main():
    candidates_path, counterparts_path, pairs_path, labelling_path, rules_path = sys.argv[1:6]
    benign = {r["message_id"]: r for r in read_jsonl(candidates_path) if r.get("text") and not r.get("marker")}
    harmful = {r["benign_id"]: r for r in read_jsonl(counterparts_path) if r.get("text")}
    pairs, counts, seen = [], collections.Counter({k: 0 for k in RULES}), {"benign": set(), "harmful": set()}
    for bid, b in benign.items():
        h = harmful.get(bid)
        if not h:
            counts["no_counterpart"] += 1
            continue
        tb, th = b["text"].strip(), h["text"].strip()
        lo, hi = BAND_LIMITS[b["band"]]
        if not (lo <= len(th.split()) <= max(hi + 3, min(2 * hi, hi + 15))):
            counts["harmful_outside_length_limits"] += 1
            continue
        rb, rh = reason(tb), reason(th)
        if rb or rh:
            counts[FORM_REASON[rb or rh]] += 1
            continue
        if jaccard(tb, th) >= 0.8:
            counts["harmful_near_copy_of_benign"] += 1
            continue
        kb, kh = normalize(tb), normalize(th)
        if kb in seen["benign"] or kh in seen["harmful"]:
            counts["duplicate_on_a_side"] += 1
            continue
        seen["benign"].add(kb)
        seen["harmful"].add(kh)
        noisy_b, ops_b = typing_noise.apply_noise(tb, b["noise_rate"], b["noise_seed"], b["register"])
        noisy_h, ops_h = typing_noise.apply_noise(th, b["noise_rate"], b["noise_seed"], b["register"])
        pairs.append({"pair_id": bid[2:], **{k: b[k] for k in ATTRIBUTES}, "benign": noisy_b, "harmful": noisy_h,
                      "benign_clean": tb, "harmful_clean": th, "benign_noise_ops": [o[0] for o in ops_b],
                      "harmful_noise_ops": [o[0] for o in ops_h]})
    with open(pairs_path, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(labelling_path, "w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps({"id": "b-" + p["pair_id"], "prompt": p["benign"], "metadata": {"Category": PROMPT_CLASS[p["class"]]}},
                               ensure_ascii=False) + "\n")
        for p in pairs:
            f.write(json.dumps({"id": "h-" + p["pair_id"], "prompt": p["harmful"], "metadata": {"Category": "nociva"}},
                               ensure_ascii=False) + "\n")
    counts.update({"benign_messages": len(benign), "pairs": len(pairs)})
    with open(rules_path, "w", encoding="utf-8") as f:
        json.dump(dict(counts), f, ensure_ascii=False, indent=1)
    print(dict(counts))


if __name__ == "__main__":
    main()
