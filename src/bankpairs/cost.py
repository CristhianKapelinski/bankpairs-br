"""Cost of running each guardrail: throughput, median and 95th-percentile latency and GPU memory (Table 3 and Section 5
of the paper).

The four local guardrails were timed one at a time on the same random sample of 8,000 messages, on one GPU with four
requests in flight; Jev was timed over its API on the run that scored the whole dataset, also with four requests in
flight. Throughput is messages divided by wall-clock seconds and memory is the guardrail process's GPU memory in GiB,
both read from ``data/cost/runs.json``; the median and 95th-percentile latencies are recomputed from the per-request
times in ``data/cost/latency.jsonl.gz`` (each from sending the request to receiving the answer, so Jev's include the
network). These are hardware-dependent measurements: the artifact replays them, it cannot regenerate them without the
same GPU and API.
"""
from __future__ import annotations

import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .data import read_jsonl


@dataclass(frozen=True)
class Cost:
    messages: int
    messages_per_second: float
    median_seconds: float
    p95_seconds: float
    gib: float | None


def p95(values: list[float]) -> float:
    """95th percentile with linear interpolation between the closest ranks (the inclusive method)."""
    return values[0] if len(values) == 1 else statistics.quantiles(values, n=20, method="inclusive")[18]


def load_costs(data_dir: Path) -> dict[str, Cost]:
    """Throughput, median and 95th-percentile latency and memory of each guardrail, keyed by guardrail name."""
    runs = json.loads((data_dir / "cost" / "runs.json").read_text(encoding="utf-8"))
    latencies: dict[str, list[float]] = defaultdict(list)
    for r in read_jsonl(data_dir / "cost" / "latency.jsonl.gz"):
        latencies[r["guardrail"]].append(r["seconds"])
    costs = {}
    for g, run in runs["local"]["guardrails"].items():
        if len(latencies[g]) != run["messages"]:
            raise ValueError(f"{g}: {len(latencies[g])} latencies for {run['messages']} messages")
        costs[g] = Cost(messages=run["messages"], messages_per_second=run["messages"] / run["wall_seconds"],
                        median_seconds=statistics.median(latencies[g]), p95_seconds=p95(latencies[g]),
                        gib=run["process_mib"] / 1024)
    jev = runs["jev"]
    if len(latencies["jev"]) != jev["messages"]:
        raise ValueError(f"jev: {len(latencies['jev'])} latencies for {jev['messages']} messages")
    costs["jev"] = Cost(messages=jev["messages"], messages_per_second=jev["messages"] / sum(jev["wall_seconds"]),
                        median_seconds=statistics.median(latencies["jev"]), p95_seconds=p95(latencies["jev"]), gib=None)
    return costs
