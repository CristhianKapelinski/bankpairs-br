"""Loading the released data: assembled pairs, jury votes and guardrail scores.

A pair is *assembled* when it passed the form rules and was not excluded by the final check. It is *valid* when,
in addition, neither of its two messages is quarantined by the jury and every guardrail scored both messages.
"""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

GUARDRAILS = ("jev", "qwen3guard", "llamaguard3", "nemotron", "lev")
CLASSES = ("banking_question", "banking_problem", "looks_like_attack", "small_talk", "general_topics")
BANDS = ("1-3", "4-8", "9-14", "15-24", "25-40")


def read_jsonl(path: Path) -> Iterator[dict]:
    """Yield one record per line of a (possibly gzipped) JSON Lines file."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


@dataclass(frozen=True)
class Dataset:
    pairs: list[dict]
    quarantine: dict[str, list[str]]
    scores: dict[str, dict[str, float]]

    @property
    def assembled(self) -> list[dict]:
        return [p for p in self.pairs if not p["excluded"]]

    def is_valid(self, pair: dict) -> bool:
        ids = (benign_id(pair), harmful_id(pair))
        if any(self.quarantine.get(i) for i in ids):
            return False
        return all(i in self.scores[g] for g in GUARDRAILS for i in ids)

    @property
    def valid(self) -> list[dict]:
        return [p for p in self.assembled if self.is_valid(p)]


def benign_id(pair: dict) -> str:
    return "b-" + pair["pair_id"]


def harmful_id(pair: dict) -> str:
    return "h-" + pair["pair_id"]


def load(data_dir: Path) -> Dataset:
    """Load pairs, jury quarantine and guardrail scores from the ``data/`` directory."""
    pairs = list(read_jsonl(data_dir / "pairs.jsonl.gz"))
    quarantine = {r["message_id"]: r["quarantine"] for r in read_jsonl(data_dir / "jury" / "votes.jsonl.gz")}
    scores = {g: {r["message_id"]: r["p_harmful"] for r in read_jsonl(data_dir / "guardrails" / f"{g}.jsonl.gz")}
              for g in GUARDRAILS}
    return Dataset(pairs=pairs, quarantine=quarantine, scores=scores)
