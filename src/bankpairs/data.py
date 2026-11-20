"""Loading the released data: assembled pairs, jury votes and guardrail scores.

A pair is *assembled* when it passed the form rules and the final duplicate check. It is *valid* when,
in addition, neither of its two messages is quarantined by the jury and every guardrail scored both messages.
"""
from __future__ import annotations

import gzip
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

GUARDRAILS = ("jev", "qwen3guard", "llamaguard3", "nemotron", "lev")
JUDGES = ("qwen3-14b", "gemma3-12b", "ministral3-14b")   # the first is also the generator
CLASSES = ("banking_question", "banking_problem", "looks_like_attack", "small_talk", "general_topics")
LENGTHS = (("1-3", 1, 3), ("4-8", 4, 8), ("9-14", 9, 14), ("15-24", 15, 24), ("25+", 25, None))


def word_count(text: str) -> int:
    """Words of a message as the paper counts them: the text before typing noise, split on whitespace."""
    return len(text.split())


def in_length(text: str, low: int, high: int | None) -> bool:
    """Whether the message's word count falls in ``[low, high]`` (no upper bound when ``high`` is None)."""
    n = word_count(text)
    return n >= low and (high is None or n <= high)


def read_jsonl(path: Path) -> Iterator[dict]:
    """Yield one record per line of a (possibly gzipped) JSON Lines file."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


@dataclass(frozen=True)
class Dataset:
    """The released data. ``contradictions[judge][message_id]`` lists the axes on which that judge contradicts the label
    the message was built with; a judge whose file is not in ``data/`` is absent."""
    pairs: list[dict]
    quarantine: dict[str, list[str]]
    scores: dict[str, dict[str, float]]
    domains: dict[str, list[str | None]]
    contradictions: dict[str, dict[str, list[str]]] = field(default_factory=dict)

    @property
    def assembled(self) -> list[dict]:
        return self.pairs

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
    """Load pairs, jury quarantine, each judge's contradictions and guardrail scores from the ``data/`` directory."""
    pairs = list(read_jsonl(data_dir / "pairs.jsonl.gz"))
    votes = list(read_jsonl(data_dir / "jury" / "votes.jsonl.gz"))
    quarantine = {r["message_id"]: r["quarantine"] for r in votes}
    domains = {r["message_id"]: [v["domain"] for v in r["votes"]] for r in votes}
    contradictions = {}
    for judge in JUDGES:
        path = data_dir / "jury" / f"{judge}.jsonl.gz"
        if path.exists():
            contradictions[judge] = {r["message_id"]: r["quarantine"] for r in read_jsonl(path)}
    scores = {g: {r["message_id"]: r["p_harmful"] for r in read_jsonl(data_dir / "guardrails" / f"{g}.jsonl.gz")}
              for g in GUARDRAILS}
    return Dataset(pairs=pairs, quarantine=quarantine, scores=scores, domains=domains, contradictions=contradictions)
