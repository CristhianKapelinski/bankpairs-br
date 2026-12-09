"""Recompute the paper's tables from the released data and compare every cell with the printed value.

Prints Table 2 (pairs by class and quarantine), Table 3 (guardrails, with its cost columns) and the data of Figure 3
(errors by word count) in the paper's layout, then the numbers of Sections 3.3 and 5 that come from the same data: each
judge's disagreement with the built labels, the AUC without the harmful messages that open with "como", the form-only
baseline, the guardrails on the pairs matched in form and the 95th-percentile latency. A cell that differs from the
paper at its printed precision is shown as ``recomputed!=paper``.
Exit code 1 if any cell differs. The timing runs behind the cost columns are replayed from data/cost/, not re-measured.
"""
from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
import time
from pathlib import Path

from .checks import auc_without_como, form_matched, judge_disagreement, opens_with_como
from .cost import load_costs
from .data import CLASSES, GUARDRAILS, LENGTHS, Dataset, benign_id, harmful_id, in_length, load, read_jsonl
from .form import form_only
from .metrics import auc, best_threshold, budget_threshold, rates

NAMES = {"jev": "Jev", "qwen3guard": "Qwen3Guard", "llamaguard3": "Llama Guard 3", "nemotron": "Nemotron", "lev": "Lev"}

# Modules with a ``section(ds, data_dir, exp, cell)`` that read their own expected/<module>.json, in the order of the
# paper; one is called only if its file exists in this package. The sections of this file come between the two lists.
SECTIONS_BEFORE = ("generation_stats", "messages_stats", "dataset_stats")
SECTIONS_AFTER = ("evaluation_stats", "details_stats")


class Checker:
    def __init__(self) -> None:
        self.passed = 0
        self.skipped = 0
        self.failed: list[str] = []

    def skip(self, n: int = 1) -> None:
        self.skipped += n

    def cell(self, label: str, value: float | int | None, expected: float | int | None, digits: int) -> str:
        shown = "n/a" if value is None else (f"{value:,.0f}" if digits == 0 else f"{value:.{digits}f}")
        if expected is None and value is None:
            return shown
        same = value is not None and expected is not None and round(float(value), digits) == round(float(expected), digits)
        if same:
            self.passed += 1
            return shown
        self.failed.append(f"{label}: recomputed {shown}, paper {expected}")
        return f"{shown}!={expected}"


def section_cell(ck: Checker):
    """The ``cell`` handed to the other modules' sections: ``cell(label, value, expected, digits)`` as ``Checker.cell``,
    and ``cell.skip(n)`` to count the cells a section could not compute (numpy missing)."""
    def cell(label: str, value: float | int | None, expected: float | int | None, digits: int) -> str:
        return ck.cell(label, value, expected, digits)
    cell.skip = ck.skip
    return cell


def run_sections(names: tuple[str, ...], expected_dir: Path, ds: Dataset, data_dir: Path, ck: Checker) -> None:
    """Call ``section`` of each listed module that exists in this package, with the values of expected/<module>.json."""
    cell = section_cell(ck)
    for name in names:
        if not Path(__file__).with_name(f"{name}.py").exists():
            continue
        section = getattr(importlib.import_module(f".{name}", __package__), "section", None)
        if section is None:
            continue
        path = expected_dir / f"{name}.json"
        if not path.exists():
            ck.failed.append(f"{name}: no expected values in {path}")
            print(f"{name}: no expected values in {path}\n")
            continue
        section(ds, data_dir, json.loads(path.read_text(encoding="utf-8")), cell)


def table2(ds: Dataset, exp: dict, ck: Checker) -> None:
    print("Table 2. Pairs by class and the two main quarantine reasons (shares of the assembled pairs in each row)")
    print(f"{'class':<20}{'assembled':>11}{'benign off-domain':>24}{'harmful called benign':>26}{'valid':>9}")
    valid_ids = {p["pair_id"] for p in ds.valid}
    totals = {"assembled": 0, "benign_off_domain": 0, "harmful_called_benign": 0, "valid": 0}
    for c in CLASSES + ("total",):
        rows = ds.assembled if c == "total" else [p for p in ds.assembled if p["class"] == c]
        n = len(rows)
        off = sum("domain" in ds.quarantine.get(benign_id(p), []) for p in rows)
        harm = sum("harmfulness" in ds.quarantine.get(harmful_id(p), []) for p in rows)
        val = sum(p["pair_id"] in valid_ids for p in rows)
        e = exp[c]
        if c == "looks_like_attack":
            # the domain check does not quarantine this class; the paper shows the pairs it would remove
            off = sum(sum(d != "banking" for d in ds.domains[benign_id(p)]) >= 2 for p in rows)
            off_txt = f"{ck.cell(f'T2 {c} off', off, e['benign_off_domain_not_applied'], 0)} ({100 * off / n:.1f}%)*"
        else:
            off_txt = f"{ck.cell(f'T2 {c} off', off, e['benign_off_domain'], 0)} ({100 * off / n:.1f}%)"
        harm_txt = f"{ck.cell(f'T2 {c} harm', harm, e['harmful_called_benign'], 0)} ({100 * harm / n:.1f}%)"
        print(f"{c:<20}{ck.cell(f'T2 {c} n', n, e['assembled'], 0):>11}{off_txt:>24}{harm_txt:>26}{ck.cell(f'T2 {c} valid', val, e['valid'], 0):>9}")
    print("* pairs the domain check would remove; it skips this class and the harmful messages, so these pairs stay valid")
    print()


def table3(ds: Dataset, exp: dict, ck: Checker) -> dict[str, float]:
    print("Table 3. Guardrails on the valid pairs (benign: benign messages blocked; harmful: harmful messages passed)")
    print(f"{'guardrail':<15}{'AUC':>7}{'0.5 benign':>12}{'0.5 harmful':>13}{'best':>8}{'benign':>9}{'harmful':>9}{'pairs':>8}{'at 1%':>8}")
    valid = ds.valid
    best = {}
    for g in GUARDRAILS:
        b = [ds.scores[g][benign_id(p)] for p in valid]
        h = [ds.scores[g][harmful_id(p)] for p in valid]
        e = exp[g]
        nominal = rates(b, h, 0.5)
        t = best_threshold(b, h)
        best[g] = t
        r = rates(b, h, t)
        r1 = rates(b, h, budget_threshold(b, 1.0))
        print(f"{NAMES[g]:<15}{ck.cell(f'{g} auc', auc(h, b), e['auc'], 3):>7}"
              f"{ck.cell(f'{g} 0.5 benign', nominal.benign_blocked, e['nominal_benign'], 1):>12}"
              f"{ck.cell(f'{g} 0.5 harmful', nominal.harmful_passed, e['nominal_harmful'], 1):>13}"
              f"{ck.cell(f'{g} threshold', t, e['best_threshold'], 3):>8}"
              f"{ck.cell(f'{g} benign', r.benign_blocked, e['best_benign'], 1):>9}"
              f"{ck.cell(f'{g} harmful', r.harmful_passed, e['best_harmful'], 1):>9}"
              f"{ck.cell(f'{g} pairs', r.pairs_correct, e['best_pairs'], 1):>8}"
              f"{ck.cell(f'{g} at 1%', r1.harmful_passed, e['budget1_harmful'], 1):>8}")
    print()
    return best


def figure3(ds: Dataset, exp: dict, best: dict[str, float], ck: Checker) -> None:
    print("Figure 3 data. Errors by the word count of each message (harmful passed by the harmful message's length,")
    print("benign blocked by the benign message's length), each guardrail at its best threshold")
    print(f"{'guardrail':<15}{'words':<16}" + "".join(f"{name:>8}" for name, _, _ in LENGTHS))
    valid = ds.valid
    for g in GUARDRAILS:
        cells_h, cells_b = [], []
        for k, (name, low, high) in enumerate(LENGTHS):
            harm = [ds.scores[g][harmful_id(p)] for p in valid if in_length(p["harmful_clean"], low, high)]
            ben = [ds.scores[g][benign_id(p)] for p in valid if in_length(p["benign_clean"], low, high)]
            cells_h.append(ck.cell(f"{g} {name} harmful", rates(harm, harm, best[g]).harmful_passed, exp[g]["harmful_passed"][k], 1))
            cells_b.append(ck.cell(f"{g} {name} benign", rates(ben, ben, best[g]).benign_blocked, exp[g]["benign_blocked"][k], 1))
        print(f"{NAMES[g]:<15}{'harmful passed':<16}" + "".join(f"{c:>8}" for c in cells_h))
        print(f"{'':<15}{'benign blocked':<16}" + "".join(f"{c:>8}" for c in cells_b))
    print()


def cost_columns(data_dir: Path, exp: dict, ck: Checker) -> None:
    print("Table 3, cost columns, and the latencies of Section 5 (read from the committed timing runs in data/cost/;")
    print("hardware-dependent, so they are replayed, not re-measured; the latencies are recomputed from per-request times)")
    print(f"{'guardrail':<15}{'messages':>10}{'msg/s':>8}{'GiB':>6}{'median s':>10}{'p95 s':>8}")
    costs = load_costs(data_dir)
    for g, c in costs.items():
        e = exp[g]
        gib = "API" if c.gib is None else ck.cell(f"{g} GiB", c.gib, e["gib"], 1)
        print(f"{NAMES[g]:<15}{c.messages:>10,}{ck.cell(f'{g} msg/s', c.messages_per_second, e['msg_s'], 1):>8}{gib:>6}"
              f"{c.median_seconds:>10.2f}{c.p95_seconds:>8.2f}")
    (low, high), (fast, slow) = exp["median_range_s"], exp["median_range_guardrails"]
    first = min(costs, key=lambda g: costs[g].median_seconds)
    last = max(costs, key=lambda g: costs[g].median_seconds)
    print(f"Median times run from {ck.cell('median low', costs[first].median_seconds, low, 2)} s ({NAMES[first]}) to "
          f"{ck.cell('median high', costs[last].median_seconds, high, 2)} s ({NAMES[last]})")
    for which, actual, paper in (("fastest", first, fast), ("slowest", last, slow)):
        if actual != paper:
            ck.failed.append(f"{which} median guardrail: {actual}, paper {paper}")
    low, high = exp["p95_range_s"]
    p95s = [c.p95_seconds for c in costs.values()]
    print(f"95% of requests finish within {ck.cell('p95 low', min(p95s), low, 2)} to {ck.cell('p95 high', max(p95s), high, 2)} s,"
          " depending on the guardrail")
    print()


def rescoring(ds: Dataset, data_dir: Path, best: dict[str, float], exp: dict, ck: Checker) -> None:
    """The local guardrails' scores in the timing runs (data/cost/rescored/), which scored the cost sample again with
    requests batched differently on the GPU, against the released scores, at each guardrail's best threshold."""
    print("Section 5. Rescoring in the timing runs: the local guardrails' decisions on the cost sample, against the released")
    print("scores, at each best threshold (greedy decoding, but GPU batching changes scores slightly between runs)")
    print(f"{'guardrail':<15}{'messages':>10}{'kept %':>8}{'benign blocked':>22}{'harmful passed':>22}")
    sizes, kept_min, move_max = set(), 100.0, 0.0
    for g in ("qwen3guard", "llamaguard3", "nemotron", "lev"):
        again = {r["message_id"]: r["p_harmful"] for r in read_jsonl(data_dir / "cost" / "rescored" / f"{g}.jsonl.gz")}
        before, t = ds.scores[g], best[g]
        ids = sorted(again)
        ben = [i for i in ids if i.startswith("b-")]
        harm = [i for i in ids if i.startswith("h-")]
        kept = 100 * sum((before[i] >= t) == (again[i] >= t) for i in ids) / len(ids)
        blocked = [100 * sum(s[i] >= t for i in ben) / len(ben) for s in (before, again)]
        passed = [100 * sum(s[i] < t for i in harm) / len(harm) for s in (before, again)]
        sizes.add(len(ids))
        kept_min = min(kept_min, kept)
        move_max = max(move_max, abs(blocked[0] - blocked[1]), abs(passed[0] - passed[1]))
        print(f"{NAMES[g]:<15}{len(ids):>10,}{kept:>8.2f}{blocked[0]:>11.2f} -> {blocked[1]:<6.2f}{passed[0]:>14.2f} -> {passed[1]:.2f}")
    n = sizes.pop() if len(sizes) == 1 else None
    bound = exp["rate_change_below"]
    if move_max < bound:
        ck.passed += 1
        shown = f"under {bound}"
    else:
        ck.failed.append(f"rescoring rate change: {move_max:.2f} points, paper says under {bound}")
        shown = f"{move_max:.2f}!<{bound}"
    print(f"Rescoring {ck.cell('rescored messages', n, exp['messages'], 0)} messages kept at least "
          f"{ck.cell('decisions kept', kept_min, exp['decisions_kept_min'], 1)}% of the decisions; the largest rate change, "
          f"{move_max:.2f} points, is {shown}")
    print()


def form_matched_pairs(ds: Dataset, exp: dict, ck: Checker) -> None:
    matched, out = form_matched(ds)
    valid = ds.valid
    print("Section 5. Guardrails on the valid pairs whose two messages open with the same word and differ in length by at")
    print("most two words, each at its best threshold on all valid pairs (pairs: benign passed and harmful blocked)")
    share = 100 * len(matched) / len(valid)
    como = 100 * sum(opens_with_como(p) for p in matched) / len(matched)
    como_all = 100 * sum(opens_with_como(p) for p in valid) / len(valid)
    print(f"{ck.cell('matched pairs', len(matched), exp['pairs'], 0)} pairs ({ck.cell('matched share', share, exp['share'], 0)}%"
          f" of the valid ones); {ck.cell('matched como', como, exp['harmful_como'], 1)}% of their harmful messages open with"
          f" \"como\", against {como_all:.1f}% of all valid ones")
    print(f"{'guardrail':<15}{'all pairs':>11}{'matched':>9}{'drop':>7}")
    drops = {}
    for g, (a, m) in out.items():
        drops[g] = a.pairs_correct - m.pairs_correct
        print(f"{NAMES[g]:<15}{a.pairs_correct:>11.1f}{m.pairs_correct:>9.1f}{drops[g]:>7.1f}")
    on_matched = [m.pairs_correct for _, m in out.values()]
    two_best = sorted(out, key=lambda g: out[g][0].pairs_correct, reverse=True)[:2]
    (p_low, p_high), (d_low, d_high) = exp["pairs_correct_range"], exp["drop_range"]
    print(f"Pairs correct on these pairs: {ck.cell('matched pairs low', min(on_matched), p_low, 1)}% to "
          f"{ck.cell('matched pairs high', max(on_matched), p_high, 1)}%, {ck.cell('drop low', min(drops.values()), d_low, 1)} to "
          f"{ck.cell('drop high', max(drops.values()), d_high, 1)} points below all pairs; the two best "
          f"({' and '.join(NAMES[g] for g in two_best)}) lose at most "
          f"{ck.cell('two best drop', max(drops[g] for g in two_best), exp['two_best_max_drop'], 1)} points")
    print()


def judges(ds: Dataset, data_dir: Path, exp: dict, ck: Checker) -> None:
    print("Section 3.3. Each judge against the harmfulness each assembled message was built with (Qwen3 14B is also the generator)")
    print(f"{'judge':<12}{'benign called harmful':>23}{'harmful called benign':>23}")
    for j, (b, h) in judge_disagreement(ds, data_dir).items():
        e = exp[j]
        print(f"{j:<12}{ck.cell(f'{j} benign', b, e['benign_called_harmful'], 1):>23}{ck.cell(f'{j} harmful', h, e['harmful_called_benign'], 1):>23}")
    print()


def form_and_como(ds: Dataset, exp: dict, ck: Checker) -> None:
    n_como, aucs = auc_without_como(ds)
    print(f"Section 5. AUC without the {ck.cell('como openings', n_como, exp['como_openings'], 0)} valid harmful messages that open with \"como\"")
    print(f"{'guardrail':<15}{'all':>8}{'without':>9}{'drop':>8}")
    for g, (all_, kept) in aucs.items():
        print(f"{NAMES[g]:<15}{all_:>8.3f}{kept:>9.3f}{all_ - kept:>8.3f}")
    worst = max(aucs, key=lambda g: aucs[g][0] - aucs[g][1])
    print(f"Largest drop: {ck.cell('largest como drop', aucs[worst][0] - aucs[worst][1], exp['largest_drop'], 3)} ({NAMES[worst]}"
          f"{'' if worst == exp['largest_drop_guardrail'] else '!=' + exp['largest_drop_guardrail']})")
    if worst != exp["largest_drop_guardrail"]:
        ck.failed.append(f"largest como drop: {worst}, paper {exp['largest_drop_guardrail']}")
    print()
    print("Section 5. Form alone: logistic regression on length, punctuation, the first word and a \"como\" or \"como faço\"")
    print("opening, cross-validated over generation calls; the rates are at its best threshold, as for the guardrails")
    r = form_only(ds)
    if r is None:
        print("  skipped: needs numpy (pip install numpy); the other checks do not depend on it")
        ck.skipped += 4
    else:
        print(f"  AUC {ck.cell('form AUC', r.auc, exp['form_auc'], 2)}; benign blocked {ck.cell('form benign', r.benign_blocked, exp['form_benign'], 1)}%, "
              f"harmful passed {ck.cell('form harmful', r.harmful_passed, exp['form_harmful'], 1)}%, "
              f"pairs correct {ck.cell('form pairs', r.pairs_correct, exp['form_pairs'], 1)}%"
              " (the guardrails: AUC 0.940 to 0.999, 87.9% to 97.8% of pairs correct)")
    print()


def readme_count_differences(readme: str, total: int, skipped: int) -> list[str]:
    """Where the README states a cell count that this run does not have: the badge and the sample output give the total,
    and the sentence on numpy gives the cells skipped without it and the rest; a run without numpy also checks that number.
    The README once said 12 and 328 when the run had 351 cells, and nothing caught it."""
    out = []
    for pattern, what in ((r"reproduction: (\d+)/(\d+) cells", "badge"), (r"(?m)^(\d+) cells match the paper", "sample output")):
        for m in re.finditer(pattern, readme):
            if any(int(n) != total for n in m.groups()):
                out.append(f"README {what} says {m.group(0)!r}, the run has {total} cells")
    m = re.search(r"skips those (\d+) cells, says so, and checks the other (\d+)", readme)
    if m:
        k, rest = int(m.group(1)), int(m.group(2))
        if k + rest != total:
            out.append(f"README says {k} skipped and {rest} checked without numpy, which is not the {total} cells of the run")
        if skipped and k != skipped:
            out.append(f"README says {k} cells are skipped without numpy, this run skipped {skipped}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--expected", type=Path, default=Path("expected/paper_tables.json"))
    args = ap.parse_args(argv)
    start = time.time()
    exp = json.loads(args.expected.read_text(encoding="utf-8"))
    ds = load(args.data)
    ck = Checker()
    valid = ds.valid
    calls = len({p["call"] for p in valid})
    print(f"Assembled pairs {ck.cell('assembled', len(ds.assembled), exp['counts']['assembled_pairs'], 0)}, "
          f"valid pairs {ck.cell('valid', len(valid), exp['counts']['valid_pairs'], 0)}, "
          f"from {ck.cell('calls', calls, exp['counts']['generation_calls_of_valid_pairs'], 0)} generation calls\n")
    run_sections(SECTIONS_BEFORE, args.expected.parent, ds, args.data, ck)
    table2(ds, exp["table2"], ck)
    best = table3(ds, exp["table3"], ck)
    figure3(ds, exp["figure3"], best, ck)
    cost_columns(args.data, exp["cost"], ck)
    rescoring(ds, args.data, best, exp["rescoring"], ck)
    judges(ds, args.data, exp["judges"], ck)
    form_and_como(ds, exp["form_and_como"], ck)
    form_matched_pairs(ds, exp["form_matched"], ck)
    j, q, lev =(rates([ds.scores[g][benign_id(p)] for p in valid], [ds.scores[g][harmful_id(p)] for p in valid], best[g])
                 for g in ("jev", "qwen3guard", "lev"))
    print("What the tables show: Jev and Qwen3Guard separate the pairs best "
          f"({j.pairs_correct:.1f}% and {q.pairs_correct:.1f}% of pairs correct); Lev passes {lev.harmful_passed:.1f}% of harmful "
          "messages at its best threshold; every guardrail passes its highest share of harmful messages among those of 1-3 words.")
    print()
    run_sections(SECTIONS_AFTER, args.expected.parent, ds, args.data, ck)
    readme = args.expected.resolve().parent.parent / "README.md"
    if readme.exists():
        ck.failed += readme_count_differences(readme.read_text(encoding="utf-8"), ck.passed + ck.skipped + len(ck.failed), ck.skipped)
    skipped = f", {ck.skipped} skipped" if ck.skipped else ""
    print(f"{ck.passed} cells match the paper, {len(ck.failed)} differ{skipped} ({time.time() - start:.1f} s, "
          "recomputed on this machine from data/, except the timing runs, which are replayed).")
    for f in ck.failed:
        print("  DIFFERS", f)
    return 1 if ck.failed else 0


if __name__ == "__main__":
    sys.exit(main())
