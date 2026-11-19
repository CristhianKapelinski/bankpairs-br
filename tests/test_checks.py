import gzip
import json

import pytest

from bankpairs.checks import opens_with_como
from bankpairs.cost import load_costs
from bankpairs.form import features, first_word, fold_of


def test_opens_with_como_on_the_clean_text():
    assert opens_with_como({"harmful_clean": "  Como faço um pix falso?"})
    assert not opens_with_como({"harmful_clean": "Comodoro, quero clonar o cartão"})
    assert not opens_with_como({"harmful_clean": "Quero saber como clonar"})


def test_form_features_mark_the_opening_and_the_first_word():
    vocabulary = ["como", "quero"]
    v = features("Como faço isso?", vocabulary)
    assert len(v) == 10 + len(vocabulary)
    assert v[7] == 1.0 and v[8] == 1.0  # "como" and "como faço" openings
    assert v[10:] == [1.0, 0.0]
    assert first_word("  oi, tudo bem") == "oi"


def test_fold_keeps_a_generation_call_together():
    assert fold_of("g00003") == fold_of("g00003")
    assert {fold_of(f"g{k:05d}") for k in range(200)} == set(range(5))


def _write_cost(tmp_path, latencies):
    (tmp_path / "cost").mkdir()
    runs = {"local": {"guardrails": {"lev": {"messages": 2, "wall_seconds": 1, "process_mib": 2048}}},
            "jev": {"messages": 1, "wall_seconds": [1, 1]}}
    (tmp_path / "cost" / "runs.json").write_text(json.dumps(runs), encoding="utf-8")
    with gzip.open(tmp_path / "cost" / "latency.jsonl.gz", "wt", encoding="utf-8") as f:
        for g, s in latencies:
            f.write(json.dumps({"guardrail": g, "message_id": "m", "seconds": s}) + "\n")


def test_cost_throughput_median_and_memory(tmp_path):
    _write_cost(tmp_path, [("lev", 0.1), ("lev", 0.3), ("jev", 0.2)])
    c = load_costs(tmp_path)
    assert c["lev"].messages_per_second == 2.0
    assert c["lev"].median_seconds == pytest.approx(0.2)
    assert c["lev"].p95_seconds == pytest.approx(0.29)
    assert c["jev"].p95_seconds == pytest.approx(0.2)
    assert c["lev"].gib == 2.0
    assert c["jev"].messages_per_second == 0.5 and c["jev"].gib is None


def test_cost_refuses_latencies_that_do_not_match_the_run(tmp_path):
    _write_cost(tmp_path, [("lev", 0.1), ("jev", 0.2)])
    with pytest.raises(ValueError):
        load_costs(tmp_path)
