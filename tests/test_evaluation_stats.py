import json
import random
from pathlib import Path

import pytest

from bankpairs import evaluation_stats as es
from bankpairs.checks import opens_with_como
from bankpairs.data import CLASSES, GUARDRAILS, JUDGES, Dataset
from bankpairs.metrics import THRESHOLDS, best_threshold
from bankpairs.reproduce import Checker, run_sections, section_cell

EXPECTED = Path(__file__).resolve().parents[1] / "expected" / "evaluation_stats.json"


def make_dataset(n_calls: int = 40, per_call: int = 5, seed: int = 11) -> Dataset:
    """Synthetic pairs with overlapping scores, "como" openings, all length bands, three noise levels and all classes."""
    rng = random.Random(seed)
    pairs, quarantine = [], {}
    scores: dict[str, dict[str, float]] = {g: {} for g in GUARDRAILS}
    for c in range(n_calls):
        for k in range(per_call):
            pid = f"g{c:05d}-{k}"
            harmful = " ".join(["Como" if rng.random() < 0.4 else "Quero"] + ["x"] * rng.choice([0, 2, 5, 9, 13, 20, 28]))
            benign = " ".join(["Oi"] + ["y"] * rng.choice([0, 2, 5, 9, 13, 20, 28]))
            pairs.append({"pair_id": pid, "call": f"g{c:05d}", "class": CLASSES[c % len(CLASSES)], "noise_rate": (0.0, 0.1, 0.25)[c % 3],
                          "benign": benign, "harmful": harmful, "benign_clean": benign, "harmful_clean": harmful})
            quarantine["b-" + pid] = []
            quarantine["h-" + pid] = ["harmfulness"] if rng.random() < 0.06 else []
            for g in GUARDRAILS:
                scores[g]["b-" + pid] = round(rng.random() * 0.7, 2)
                scores[g]["h-" + pid] = round(0.25 + rng.random() * 0.75, 2)
    # every judge contradicts a quarantined message on its axis; elsewhere a judge alone sometimes contradicts the domain
    judge_rng = random.Random(seed + 1)
    contradictions = {j: {m: list(axes) or (["domain"] if judge_rng.random() < 0.1 else []) for m, axes in quarantine.items()}
                      for j in JUDGES}
    return Dataset(pairs=pairs, quarantine=quarantine, scores=scores, domains={}, contradictions=contradictions)


class Recorder:
    """A ``cell`` that records what it is asked to check instead of comparing it."""

    def __init__(self) -> None:
        self.labels: list[str] = []
        self.values: dict[str, float] = {}
        self.skipped = 0

    def __call__(self, label, value, expected, digits):
        assert expected is not None and value is not None
        self.labels.append(label)
        self.values[label] = value
        return f"{value:.{digits}f}"

    def skip(self, n=1):
        self.skipped += n


class Tracked(dict):
    """A dict that notes every key path read from it, to find entries of the expected file that nothing reads."""

    def __init__(self, data: dict, seen: set[str], path: str = "") -> None:
        super().__init__({k: Tracked(v, seen, f"{path}/{k}") if isinstance(v, dict) else v for k, v in data.items()})
        self.seen, self.path = seen, path

    def __getitem__(self, key):
        self.seen.add(f"{self.path}/{key}")
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.seen.add(f"{self.path}/{key}")
        return super().get(key, default)


def leaves(data: dict, path: str = "") -> set[str]:
    out = set()
    for k, v in data.items():
        out |= leaves(v, f"{path}/{k}") if isinstance(v, dict) else {f"{path}/{k}"}
    return out


def evaluation(pairs: list[dict], jev_benign: list[float] | None = None, threshold: float = 0.5) -> es._Evaluation:
    """Hand-made valid pairs: every guardrail scores benign 0.1 and harmful 0.9, except Jev's benign scores if given."""
    n = len(pairs)
    benign = {g: [0.1] * n for g in GUARDRAILS}
    if jev_benign is not None:
        benign["jev"] = jev_benign
    return es._Evaluation(pairs, benign, {g: [0.9] * n for g in GUARDRAILS}, {g: threshold for g in GUARDRAILS})


def test_every_paragraph_is_printed_and_every_expected_value_is_read(capsys):
    pytest.importorskip("numpy")
    seen: set[str] = set()
    exp = Tracked(json.loads(EXPECTED.read_text(encoding="utf-8")), seen)
    rec = Recorder()
    es.section(make_dataset(), Path("unused"), exp, rec)
    out = capsys.readouterr().out
    for heading in ("Threshold tuned on one random half", "Bootstrap over the", "Messages of 1 to 3 words", "Typing noise:",
                    "Benign messages that look like an attack", 'open with "como"', "Section 6. The order of the guardrails",
                    "Section 6. The"):
        assert heading in out
    assert "seed 7" in out and "seed 2026" in out
    assert len(rec.labels) == len(set(rec.labels)), "two cells share a label"
    assert leaves({k: v for k, v in exp.items() if k != "_note"}) <= seen


def test_counts_follow_the_data(capsys):
    ds = make_dataset()
    valid = ds.valid
    rec = Recorder()
    es.section(ds, Path("unused"), json.loads(EXPECTED.read_text(encoding="utf-8")), rec)
    words = lambda text: len(text.split())
    como = [p for p in valid if opens_with_como(p)]
    assert rec.values["short harmful messages"] == sum(1 <= words(p["harmful_clean"]) <= 3 for p in valid)
    assert rec.values["short benign messages"] == sum(1 <= words(p["benign_clean"]) <= 3 for p in valid)
    assert rec.values["como openings"] == len(como)
    assert rec.values["other openings"] == len(valid) - len(como)
    assert rec.values["como share up to 24 words"] == pytest.approx(100 * sum(words(p["harmful_clean"]) <= 24 for p in como) / len(como))
    called_benign = [p for p in ds.assembled if "harmfulness" in ds.quarantine["h-" + p["pair_id"]]]
    assert rec.values["harmful called benign"] == len(called_benign) > 0


def test_without_numpy_the_resampling_cells_are_skipped_and_counted(monkeypatch, capsys):
    pytest.importorskip("numpy")
    ds, exp = make_dataset(), json.loads(EXPECTED.read_text(encoding="utf-8"))
    with_numpy = Recorder()
    es.section(ds, Path("unused"), exp, with_numpy)
    monkeypatch.setattr(es, "_numpy", lambda: None)
    without = Recorder()
    es.section(ds, Path("unused"), exp, without)
    out = capsys.readouterr().out
    assert "skipped: needs numpy" in out
    # the scores of the bank's policy are not in this dataset, so both runs skip those cells; numpy accounts for the rest
    assert without.skipped - with_numpy.skipped == len(set(with_numpy.labels) - set(without.labels)) > 0
    assert set(without.labels) < set(with_numpy.labels)


def test_halves_add_nothing_when_every_call_is_alike():
    np = pytest.importorskip("numpy")
    pairs = [{"call": f"g{c}"} for c in range(10) for _ in range(2)]
    benign = {g: [0.1, 0.4] * 10 for g in GUARDRAILS}
    harmful = {g: [0.6, 0.9] * 10 for g in GUARDRAILS}
    ev = es._Evaluation(pairs, benign, harmful, {g: best_threshold(benign[g], harmful[g]) for g in GUARDRAILS})
    assert all(v == (0.0, 0.0) for v in es._halves(np, ev, es._Calls(np, pairs)).values())


def test_halves_on_overlapping_scores_are_nonnegative_and_repeatable():
    np = pytest.importorskip("numpy")
    ev = es._Evaluation.of(make_dataset())
    first = es._halves(np, ev, es._Calls(np, ev.pairs))
    assert first == es._halves(np, ev, es._Calls(np, ev.pairs))
    assert all(0 <= mean <= worst for mean, worst in first.values()) and any(worst > 0 for _, worst in first.values())


def test_best_index_agrees_with_best_threshold_including_ties():
    np = pytest.importorskip("numpy")
    grid = np.array(THRESHOLDS)
    for seed in range(5):
        rng = random.Random(seed)
        benign = [round(rng.random() * 0.8, 1) for _ in range(300)]
        harmful = [round(0.2 + rng.random() * 0.8, 1) for _ in range(300)]
        b, h = np.array(benign), np.array(harmful)
        cost = 100 * ((b[:, None] >= grid).sum(0) + (h[:, None] < grid).sum(0)) / len(b)
        assert grid[es._best_index(np, grid, cost)] == best_threshold(benign, harmful)


def test_resample_matches_summing_the_drawn_calls_directly(monkeypatch):
    np = pytest.importorskip("numpy")
    monkeypatch.setattr(es, "RESAMPLES", 250)
    table = np.random.default_rng(0).integers(0, 9, size=(30, 3)).astype(float)
    out = es._resample(np, {"a": table[:, 0], "b": table[:, 1], "c": table[:, 2]}, 30)
    draws = np.random.default_rng(es.BOOTSTRAP_SEED).integers(0, 30, size=(250, 30))
    direct = table[draws].sum(axis=1)
    assert all(np.array_equal(out[k], direct[:, i]) for i, k in enumerate("abc"))


def test_bootstrap_is_repeatable_and_its_intervals_hold_the_estimate():
    np = pytest.importorskip("numpy")
    ev = es._Evaluation.of(make_dataset())
    como = [opens_with_como(p) for p in ev.pairs]
    calls = es._Calls(np, ev.pairs)
    boot = es._bootstrap(np, ev, calls, como)
    assert boot == es._bootstrap(np, ev, calls, como)
    intervals = list(boot.rates.values()) + [boot.lead] + list(boot.como_gap.values())
    assert all(low <= point <= high for point, low, high in intervals)
    assert len(boot.rates) == len(GUARDRAILS) * len(es.RATES)
    n = len(ev.pairs)
    point, _, _ = boot.rates["jev", "best_benign"]
    assert point == pytest.approx(100 * sum(s >= ev.best["jev"] for s in ev.benign["jev"]) / n)


def test_noise_rule_marks_only_the_guardrail_whose_rate_rises_by_more_than_half_a_point():
    pairs = [{"noise_rate": 0.0}] * 10 + [{"noise_rate": 0.25}] * 10
    ev = evaluation(pairs, jev_benign=[0.1] * 10 + [0.9] * 3 + [0.1] * 7)
    flags = {g: 0 for g in GUARDRAILS}
    exp = {"noise": {"benign_rises_over_half_a_point": dict(flags, jev=1), "harmful_rises_over_half_a_point": flags,
                     "benign_blocked_example": {"guardrail": "jev", "without_noise": 0.0, "with_noise": 30.0},
                     "harmful_rise_range": [0.0, 0.0]}}
    rec = Recorder()
    es._print_noise(ev, es._Cells(rec), exp)
    assert rec.values["noise benign over half a point jev"] == 1
    assert [rec.values[f"noise benign over half a point {g}"] for g in GUARDRAILS if g != "jev"] == [0] * 4
    assert [rec.values[f"noise harmful over half a point {g}"] for g in GUARDRAILS] == [0] * 5
    assert rec.values["noise example without noise"] == 0.0 and rec.values["noise example with noise"] == 30.0


def test_looks_like_attack_is_compared_with_the_other_banking_messages_only():
    pairs = [{"class": "looks_like_attack"}] * 10 + [{"class": "banking_question"}] * 10 + [{"class": "small_talk"}] * 10
    ev = evaluation(pairs, jev_benign=[0.9] * 3 + [0.1] * 7 + [0.9] + [0.1] * 9 + [0.9] * 10)
    flags = {g: 0 for g in GUARDRAILS}
    exp = {"looks_like_attack": {"blocked": {"jev": 30.0}, "other_banking": {"jev": 10.0},
                                 "blocks_more_than_other_banking": dict(flags, jev=1)}}
    rec = Recorder()
    es._print_looks_like_attack(ev, es._Cells(rec), exp)
    assert rec.values["looks like an attack jev"] == 30.0
    assert rec.values["other banking jev"] == 10.0
    assert rec.values["looks like an attack blocks more jev"] == 1
    assert rec.values["looks like an attack blocks more lev"] == 0


def test_same_order_lets_guardrails_tied_in_table_3_swap_and_catches_any_other_swap():
    reference = {"jev": 97.8, "qwen3guard": 96.8, "llamaguard3": 93.71, "nemotron": 93.66, "lev": 87.9}
    assert es._same_order(reference, {"jev": 92.3, "qwen3guard": 91.4, "llamaguard3": 87.0, "nemotron": 88.2, "lev": 77.9})
    assert not es._same_order(reference, {"jev": 91.0, "qwen3guard": 91.4, "llamaguard3": 87.0, "nemotron": 88.2, "lev": 77.9})
    assert not es._same_order(reference, {"jev": 92.3, "qwen3guard": 91.4, "llamaguard3": 87.0, "nemotron": 88.2, "lev": 88.2})


def test_without_the_generator_a_message_is_set_apart_only_when_both_other_judges_contradict_on_one_axis():
    pairs = [{"pair_id": str(k)} for k in range(4)]
    contradictions = {"qwen3-14b": {"h-0": ["harmfulness"], "h-1": ["harmfulness"]},
                      "gemma3-12b": {"h-1": ["harmfulness"], "h-2": ["domain"], "b-3": ["domain"]},
                      "ministral3-14b": {"h-1": ["harmfulness"], "h-2": ["harmfulness"], "b-3": ["domain"]}}
    ds = Dataset(pairs=pairs, quarantine={}, scores={}, domains={}, contradictions=contradictions)
    assert [p["pair_id"] for p in es._validated_without_generator(ds, pairs)] == ["0", "2"]
    assert es._validated_without_generator(Dataset(pairs=pairs, quarantine={}, scores={}, domains={}), pairs) is None


def test_como_gap_by_band_is_none_where_one_side_is_missing():
    texts = ["Como a b", "Como a b", "Quero a b", "Quero a b", "Como a b c d"]
    pairs = [{"harmful_clean": t} for t in texts]
    ev = evaluation(pairs)
    ev.harmful["jev"][:] = [0.9, 0.9, 0.9, 0.1, 0.9]
    como = [opens_with_como(p) for p in pairs]
    assert es._gap_by_band(ev, "jev", como, es._bands(ev, "harmful")) == [50.0, None, None, None, None]


def test_the_checker_receives_skips_and_a_missing_expected_file_is_a_failure(tmp_path, capsys):
    ck = Checker()
    cell = section_cell(ck)
    cell.skip(3)
    assert ck.skipped == 3 and cell("x", 1.04, 1.0, 1) == "1.0" and ck.passed == 1
    run_sections(("no_such_stats", "evaluation_stats"), tmp_path, make_dataset(), Path("unused"), ck)
    assert ck.failed == [f"evaluation_stats: no expected values in {tmp_path / 'evaluation_stats.json'}"]
    assert "no expected values" in capsys.readouterr().out


def test_run_sections_calls_a_module_that_exists_with_its_expected_file(tmp_path, capsys):
    pytest.importorskip("numpy")
    (tmp_path / "evaluation_stats.json").write_text(EXPECTED.read_text(encoding="utf-8"), encoding="utf-8")
    ck = Checker()
    run_sections(("no_such_stats", "evaluation_stats"), tmp_path, make_dataset(), Path("unused"), ck)
    assert "Section 6. The" in capsys.readouterr().out
    assert ck.passed + len(ck.failed) > 20
