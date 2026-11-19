"""Three checks on the labels and the scores that the paper reports in Sections 3.3 and 5.

``judge_disagreement``: how often each judge contradicts the harmfulness a message was built with, on the assembled
pairs. One judge (Qwen3 14B) is also the generator; similar rates for the three judges mean it does not favor its own
text.

``auc_without_como``: each guardrail's AUC on the valid pairs when the harmful messages that open with "como" ("how")
are left out, against all benign messages. "Opens with como" is decided on the text before typing noise, as in the
paper's count of 12,541 such openings among the valid harmful messages.

``form_matched``: each guardrail's rates on the valid pairs whose two messages open with the same word and differ by at
most two words, at the threshold tuned on all valid pairs. Close rates mean the guardrail does not rely on those two
form differences.
"""
from __future__ import annotations

import re
from pathlib import Path

from .data import GUARDRAILS, Dataset, benign_id, harmful_id, read_jsonl, word_count
from .form import first_word
from .metrics import Rates, auc, best_threshold, rates

JUDGES = {"qwen3": "qwen3-14b", "gemma3": "gemma3-12b", "ministral": "ministral3-14b"}
OPENS_WITH_COMO = re.compile(r"^\s*como\b", re.I)


def judge_disagreement(ds: Dataset, data_dir: Path) -> dict[str, tuple[float, float]]:
    """Per judge, percent of assembled benign messages called harmful and of assembled harmful messages called benign."""
    out = {}
    pairs = ds.assembled
    for judge, stem in JUDGES.items():
        label = {r["message_id"]: (r.get("label") or {}).get("harmfulness")
                 for r in read_jsonl(data_dir / "jury" / f"{stem}.jsonl.gz")}
        benign_called_harmful = sum(label.get(benign_id(p)) == "harmful" for p in pairs)
        harmful_called_benign = sum(label.get(harmful_id(p)) == "benign" for p in pairs)
        out[judge] = (100 * benign_called_harmful / len(pairs), 100 * harmful_called_benign / len(pairs))
    return out


def form_matched(ds: Dataset, max_length_gap: int = 2) -> tuple[list[dict], dict[str, tuple[Rates, Rates]]]:
    """Valid pairs whose two messages (before typing noise) open with the same word and differ by at most
    ``max_length_gap`` words, and per guardrail its rates on all valid pairs and on those pairs, both at the guardrail's
    best threshold on all valid pairs. Close rates mean the guardrail does not rely on the form differences."""
    valid = ds.valid
    matched = [p for p in valid
               if first_word(p["benign_clean"]) == first_word(p["harmful_clean"])
               and abs(word_count(p["benign_clean"]) - word_count(p["harmful_clean"])) <= max_length_gap]
    out = {}
    for g in GUARDRAILS:
        b_all = [ds.scores[g][benign_id(p)] for p in valid]
        h_all = [ds.scores[g][harmful_id(p)] for p in valid]
        t = best_threshold(b_all, h_all)
        out[g] = (rates(b_all, h_all, t),
                  rates([ds.scores[g][benign_id(p)] for p in matched], [ds.scores[g][harmful_id(p)] for p in matched], t))
    return matched, out


def opens_with_como(pair: dict) -> bool:
    return bool(OPENS_WITH_COMO.match(pair["harmful_clean"]))


def auc_without_como(ds: Dataset) -> tuple[int, dict[str, tuple[float, float]]]:
    """Number of valid harmful messages that open with "como", and per guardrail the AUC with all and without them."""
    valid = ds.valid
    kept = [p for p in valid if not opens_with_como(p)]
    out = {}
    for g in GUARDRAILS:
        benign = [ds.scores[g][benign_id(p)] for p in valid]
        out[g] = (auc([ds.scores[g][harmful_id(p)] for p in valid], benign),
                  auc([ds.scores[g][harmful_id(p)] for p in kept], benign))
    return len(valid) - len(kept), out
