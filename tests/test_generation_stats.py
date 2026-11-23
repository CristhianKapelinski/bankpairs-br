import copy
import gzip
import json

from bankpairs.data import Dataset, read_jsonl
from bankpairs.generation_stats import section


class Checker:
    """The contract of ``cell``: compare at the printed precision, count passes, keep failures, return the string to print."""

    def __init__(self):
        self.passed = 0
        self.failed = []

    def cell(self, label, value, expected, digits):
        shown = f"{value:,.0f}" if digits == 0 else f"{value:.{digits}f}"
        if round(float(value), digits) == round(float(expected), digits):
            self.passed += 1
            return shown
        self.failed.append(f"{label}: recomputed {shown}, paper {expected}")
        return f"{shown}!={expected}"


CLASSES_OF_CALLS = (["banking_question"] * 3 + ["banking_problem"] * 3 + ["looks_like_attack"] * 2 + ["small_talk", "general_topics"])
CALLS = [f"g{k:05d}" for k in range(10)]


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _build(tmp_path):
    """Synthetic generation files: 21 triples (20 with 100 or more complaints, one of them huge), 6 list topics,
    8 personas from 4 seeds and 2 life circumstances, 5 situations; and ten generation calls of known classes."""
    triples = [("S0", "G", "fraude grande", 1000)] + [(f"S{i}", "G", f"problema {i}", 100) for i in range(1, 20)] + [("Sx", "G", "raro", 50)]
    frequent_total = sum(v for *_, v in triples if v >= 100)
    _write(tmp_path / "generation" / "complaint_triples.jsonl.gz",
           [{"subject": a, "group": g, "problem": p, "complaints": v, "topic_id": None} for a, g, p, v in triples])
    topics = []
    for i, (a, g, p, v) in enumerate(t for t in triples if t[3] >= 100):
        topics.append({"id": f"cg{i:03d}", "source": "complaint_triple", "class": "looks_like_attack" if i == 0 else "banking_problem",
                       "topic": f"{a} ({g})", "subject": a, "group": g, "problem": p, "intent": None, "complaints": v,
                       "calls": max(1, min(40, round(500 * v / frequent_total)))})
    for source, n in (("banking77", 2), ("minds14", 1), ("small_talk_list", 1), ("general_topics_list", 2)):
        for k in range(n):
            topics.append({"id": f"{source}{k}", "source": source, "class": "banking_question", "topic": "x", "subject": None, "group": None,
                           "problem": None, "intent": None, "complaints": None, "calls": 4})
    _write(tmp_path / "generation" / "topics.jsonl.gz", topics)
    personas = [{"id": f"per-s{s:03d}-{k}", "seed": f"s{s:03d}", "origin": "seed" if k == 0 else "expansion", "life_circumstance": f"c{s % 2}"}
                for s in range(4) for k in range(2)]
    _write(tmp_path / "generation" / "personas.jsonl.gz", personas)
    classes = ["banking_question", "banking_problem", "looks_like_attack", "small_talk", "general_topics"]
    situations = [{"id": f"sit-{c}", "class": c, "topic_id": "x", "topic_call": 0, "text": "t",
                   "rewritten": c in ("banking_question", "banking_problem", "looks_like_attack")} for c in classes]
    _write(tmp_path / "generation" / "situations.jsonl.gz", situations)
    pairs = [{"pair_id": f"{call}-0", "call": call, "class": cls, "persona_id": "per-s000-0", "situation_id": f"sit-{cls}"}
             for call, cls in zip(CALLS, CLASSES_OF_CALLS)]
    return Dataset(pairs=pairs, quarantine={}, scores={}, domains={})


EXPECTED = {
    "complaints": 2950, "attack_complaints": 1000, "attack_one_in": 3, "triples": 21, "frequent_triples": 20, "coverage_pct": 98,
    "calls_min": 17, "calls_max": 40, "topics_at_cap": 1, "topics_at_floor": 0, "banking77_intents": 2, "minds14_intents": 1, "small_talk_topics": 1,
    "general_topics": 2, "class_quota_pct": {"banking_question": 30, "banking_problem": 30, "looks_like_attack": 20, "small_talk": 10, "general_topics": 10},
    "banking_call_share_pct": 60, "situations": 5, "personas": 8, "seeds": 4, "relationships": 2, "circumstances": 2,
    "missing_persona_ids": 0, "missing_situation_ids": 0, "class_mismatches": 0, "rewrite_exceptions": 0,
}


def _run(tmp_path, exp=None, ds=None):
    ds = ds or _build(tmp_path)
    ck = Checker()
    section(ds, tmp_path, exp or copy.deepcopy(EXPECTED), ck.cell)
    return ck


def test_every_number_is_recomputed_and_matches(tmp_path, capsys):
    ck = _run(tmp_path)
    out = capsys.readouterr().out
    assert ck.failed == []
    assert ck.passed == 30
    assert "2,950 complaints, summed over the 21 distinct" in out
    assert "1,000 concern charges or withdrawals the customer did not recognize or contract" in out and "one in 3" in out
    assert "20 triples have 100 or more complaints and cover 98% of the complaints" in out
    assert "at least 17, at most 40; 1 topic reaches the cap (0 sit at one call)" in out
    assert "20 of the 20 topics have the complaint count of their triple" in out
    assert "banking questions and problems are 60% of the calls" in out
    assert "8 personas from 4 seeds: 2 relationships with the bank x 2 life circumstances" in out


def test_a_number_that_differs_from_the_paper_is_flagged(tmp_path):
    exp = copy.deepcopy(EXPECTED)
    exp["banking_call_share_pct"] = 66.7  # "two thirds" against the 60% of the synthetic calls
    exp["complaints"] = 2951
    ck = _run(tmp_path, exp)
    assert sorted(f.split(":")[0] for f in ck.failed) == ["banking share", "complaints"]


def test_a_class_share_far_from_its_quota_is_flagged_and_a_near_one_is_not(tmp_path, capsys):
    exp = copy.deepcopy(EXPECTED)
    exp["class_quota_pct"]["banking_question"] = 90  # observed 30% over ten calls
    exp["class_quota_pct"]["small_talk"] = 20  # observed 10%, but ten calls cannot tell 10% from 20%
    ck = _run(tmp_path, exp)
    out = capsys.readouterr().out
    assert [f.split(":")[0] for f in ck.failed] == ["share banking_question"]
    assert "banking question 30!=90% (observed 30.0%)" in out and "small talk 20% (observed 10.0%)" in out


def test_pairs_that_point_to_missing_or_mismatched_records_are_counted(tmp_path):
    ds = _build(tmp_path)
    ds.pairs[0]["persona_id"] = "per-unknown"
    ds.pairs[1]["situation_id"] = "sit-unknown"
    ds.pairs[2]["situation_id"] = "sit-small_talk"
    ck = _run(tmp_path, ds=ds)
    assert sorted(f.split(":")[0] for f in ck.failed) == ["class mismatches", "missing personas", "missing situations"]
    # the mismatch count includes the pair of the unknown situation, whose class cannot be checked
    assert "class mismatches: recomputed 2" in " ".join(ck.failed)


def test_a_situation_that_breaks_the_rewrite_rule_is_flagged(tmp_path):
    ds = _build(tmp_path)
    rows = list(read_jsonl(tmp_path / "generation" / "situations.jsonl.gz"))
    rows[3]["rewritten"] = True  # a small-talk situation marked as rewritten
    _write(tmp_path / "generation" / "situations.jsonl.gz", rows)
    ck = _run(tmp_path, ds=ds)
    assert [f.split(":")[0] for f in ck.failed] == ["rewrite exceptions"]
