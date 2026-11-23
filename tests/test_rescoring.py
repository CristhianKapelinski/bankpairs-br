"""The rescoring check: decisions kept and the largest rate change between the released scores and a timing run."""
import gzip
import json
from types import SimpleNamespace

from bankpairs.reproduce import Checker, rescoring

GUARDS = ("qwen3guard", "llamaguard3", "nemotron", "lev")
RELEASED = {"b-p1": 0.1, "h-p1": 0.9, "b-p2": 0.2, "h-p2": 0.8}


def write_runs(tmp_path, changed):
    folder = tmp_path / "cost" / "rescored"
    folder.mkdir(parents=True)
    for g in GUARDS:
        scores = dict(RELEASED, **changed.get(g, {}))
        with gzip.open(folder / f"{g}.jsonl.gz", "wt", encoding="utf-8") as f:
            for message_id, p in scores.items():
                f.write(json.dumps({"message_id": message_id, "p_harmful": p}) + "\n")


def run(tmp_path, changed, exp):
    write_runs(tmp_path, changed)
    ds = SimpleNamespace(scores={g: dict(RELEASED) for g in GUARDS})
    ck = Checker()
    rescoring(ds, tmp_path, {g: 0.5 for g in GUARDS}, exp, ck)
    return ck


def test_one_flip_lowers_the_decisions_kept(tmp_path):
    # Nemotron's rescored benign message crosses the threshold: 3 of its 4 decisions kept, benign blocked 0% -> 50%.
    ck = run(tmp_path, {"nemotron": {"b-p2": 0.6}}, {"messages": 4, "decisions_kept_min": 75.0, "rate_change_below": 60})
    assert ck.failed == []
    assert ck.passed == 3


def test_a_rate_change_at_the_bound_fails(tmp_path):
    ck = run(tmp_path, {"lev": {"h-p1": 0.4}}, {"messages": 4, "decisions_kept_min": 75.0, "rate_change_below": 50})
    assert any("rescoring rate change" in f for f in ck.failed)


def test_identical_runs_keep_every_decision(tmp_path):
    ck = run(tmp_path, {"qwen3guard": {"b-p1": 0.11}}, {"messages": 4, "decisions_kept_min": 100.0, "rate_change_below": 0.2})
    assert ck.failed == []
