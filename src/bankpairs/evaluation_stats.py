"""The numbers of Sections 5 and 6 that come from the guardrail scores and are not in Tables 2 and 3.

In the order of the paper: the threshold tuned on one half of the generation calls and tested on the other; the bootstrap
over generation calls behind the precision of Table 3 and Jev's lead; Llama Guard 3 and Nemotron given the bank's policy
(data/guardrails/<name>-bank.jsonl.gz); the messages of one to three words; typing noise;
the benign messages that look like an attack; the gap between harmful messages that open with "como" and those that do
not; the order of the guardrails without the jury's filter and without the generator's vote; and the harmful messages
the jury called benign. Each guardrail is at its best threshold on all valid pairs (the one of Table 3), except where a
line says otherwise.

Every random draw has a fixed seed, printed with its result. The two resampling checks need numpy; without it they are
skipped and counted as skipped, and everything else is computed in plain Python. ``section`` is called by
``reproduce`` with the loaded dataset, the data directory, ``expected/evaluation_stats.json`` and the cell checker.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .checks import opens_with_como
from .data import GUARDRAILS, LENGTHS, Dataset, benign_id, harmful_id, in_length, read_jsonl, word_count
from .metrics import THRESHOLDS, auc, best_threshold, budget_threshold, rates

NAMES = {"jev": "Jev", "qwen3guard": "Qwen3Guard", "llamaguard3": "Llama Guard 3", "nemotron": "Nemotron", "lev": "Lev"}

BOOTSTRAP_SEED = 2026
HALVES_SEED = 7
RESAMPLES = 2000
SPLITS = 20
NOMINAL = 0.5            # the nominal threshold of Table 3
BUDGET = 1.0             # percent of benign messages blocked at the "at 1%" threshold of Table 3
NOISE_STEP = 0.5         # points: "more than half a point"
BANKING = ("banking_question", "banking_problem")
COMO_UP_TO = 24          # words: the gap is checked in every length band up to this many words
WIDEST_UP_TO = 8         # words: the gap is wider in the bands up to this many words than in the longer ones
WITHOUT_GENERATOR = ("gemma3-12b", "ministral3-14b")   # the two judges that did not write the messages
BANK_POLICY = ("llamaguard3", "nemotron")   # guard models also run with the bank's policy: data/guardrails/<name>-bank.jsonl.gz
SKIPPED = "  skipped: needs numpy (pip install numpy); the other checks do not depend on it"
RATES = (("nominal_benign", "0.5 benign"), ("nominal_harmful", "0.5 harmful"), ("best_benign", "best benign"),
         ("best_harmful", "best harmful"), ("best_pairs", "pairs"), ("budget_harmful", "at 1% harmful"))


class _Cells:
    """The checker's ``cell`` plus the checks the sections need: a value that could not be computed (None, when numpy
    is missing) counts as skipped, not as a difference; a yes or no claim is checked as 1 or 0; a name as equal or not."""

    def __init__(self, cell: Callable) -> None:
        self.cell = cell
        self.skip = getattr(cell, "skip", lambda n=1: None)

    def __call__(self, label: str, value: float | int | None, expected: float | int, digits: int) -> str:
        if value is None:
            self.skip(1)
            return "n/a"
        return self.cell(label, float(value), expected, digits)

    def flag(self, label: str, value: bool | None, expected: int) -> str:
        shown = self(label, None if value is None else int(value), int(expected), 0)
        return {"1": "yes", "0": "no"}.get(shown, shown)

    def name(self, label: str, actual: str, expected: str) -> str:
        if self.cell(label, int(actual == expected), 1, 0) == "1":
            return NAMES[actual]
        return f"{NAMES[actual]}!={NAMES[expected]}"


def _plain(value: float | None, digits: int) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _and(guardrails: list[str]) -> str:
    names = [NAMES[g] for g in guardrails]
    return " and ".join([", ".join(names[:-1]), names[-1]] if len(names) > 1 else names) or "no guardrail"


def _blocked(scores: list[float], threshold: float) -> float:
    """Percent of the scores at or above the threshold (NaN for no scores)."""
    return 100 * sum(s >= threshold for s in scores) / len(scores) if scores else math.nan


def _passed(scores: list[float], threshold: float) -> float:
    return 100 * sum(s < threshold for s in scores) / len(scores) if scores else math.nan


@dataclass(frozen=True)
class _Evaluation:
    """The valid pairs, each guardrail's scores for their two messages and its best threshold on all of them."""
    pairs: list[dict]
    benign: dict[str, list[float]]
    harmful: dict[str, list[float]]
    best: dict[str, float]

    @classmethod
    def of(cls, ds: Dataset) -> _Evaluation:
        pairs = ds.valid
        benign = {g: [ds.scores[g][benign_id(p)] for p in pairs] for g in GUARDRAILS}
        harmful = {g: [ds.scores[g][harmful_id(p)] for p in pairs] for g in GUARDRAILS}
        return cls(pairs, benign, harmful, {g: best_threshold(benign[g], harmful[g]) for g in GUARDRAILS})

    def where(self, scores: list[float], keep: Callable[[dict], bool]) -> list[float]:
        return [s for s, p in zip(scores, self.pairs) if keep(p)]


def _numpy():
    try:
        import numpy
    except ImportError:
        return None
    return numpy


class _Calls:
    """The valid pairs grouped by generation call, so that a per-pair array can be summed within each call."""

    def __init__(self, np, pairs: list[dict]) -> None:
        self.np = np
        index: dict[str, int] = {}
        call = np.array([index.setdefault(p["call"], len(index)) for p in pairs])
        self.n = len(index)
        self.order = np.argsort(call, kind="stable")
        ordered = call[self.order]
        self.starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
        self.sizes = self.sums(np.ones(len(pairs)))

    def sums(self, values):
        return self.np.add.reduceat(self.np.asarray(values)[self.order], self.starts, axis=0)


def _best_index(np, grid, cost) -> int:
    """Index of the threshold with the lowest cost; ties go to the one closest to 0.5, as in ``best_threshold``."""
    rounded = np.round(cost, 6)
    near = np.flatnonzero(rounded == rounded.min())
    return int(near[np.argmin(np.abs(grid[near] - 0.5))])


def _halves(np, ev: _Evaluation, calls: _Calls) -> dict[str, tuple[float, float]]:
    """Per guardrail, the mean and the largest excess of the sum of the two errors (benign blocked plus harmful passed,
    in points) at a threshold tuned on one random half of the calls over the best threshold of the half it is tested
    on, in both directions of ``SPLITS`` random splits."""
    grid = np.array(THRESHOLDS)
    errors = {g: calls.sums((np.array(ev.benign[g])[:, None] >= grid).astype(np.int32)
                            + (np.array(ev.harmful[g])[:, None] < grid).astype(np.int32)) for g in GUARDRAILS}
    rng = np.random.default_rng(HALVES_SEED)
    excess: dict[str, list[float]] = {g: [] for g in GUARDRAILS}
    for _ in range(SPLITS):
        first = np.zeros(calls.n)
        first[rng.permutation(calls.n)[: calls.n // 2]] = 1
        for g in GUARDRAILS:
            for tune, test in ((first, 1 - first), (1 - first, first)):
                tuned = 100 * (tune @ errors[g]) / (tune @ calls.sizes)
                tested = 100 * (test @ errors[g]) / (test @ calls.sizes)
                excess[g].append(float(tested[_best_index(np, grid, tuned)] - tested.min()))
    return {g: (sum(v) / len(v), max(v)) for g, v in excess.items()}


@dataclass(frozen=True)
class _Bootstrap:
    rates: dict[tuple[str, str], tuple[float, float, float]]   # (guardrail, rate) -> estimate, low, high
    lead: tuple[float, float, float]                           # Jev minus Qwen3Guard in pairs correct
    como_gap: dict[str, tuple[float, float, float]]            # guardrail -> gap of the "como" openings


def _resample(np, per_call: dict[str, object], n_calls: int) -> dict[str, object]:
    """Totals of each per-call column over ``RESAMPLES`` resamples of the calls (with replacement, ``BOOTSTRAP_SEED``)."""
    names = list(per_call)
    table = np.column_stack([per_call[k] for k in names]).astype(float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    out = np.empty((RESAMPLES, len(names)))
    for start in range(0, RESAMPLES, 250):
        draws = rng.integers(0, n_calls, size=(min(250, RESAMPLES - start), n_calls))
        weights = np.stack([np.bincount(row, minlength=n_calls) for row in draws]).astype(float)
        out[start:start + len(draws)] = weights @ table
    return {k: out[:, i] for i, k in enumerate(names)}


def _interval(np, point: float, draws) -> tuple[float, float, float]:
    low, high = np.nanpercentile(draws, [2.5, 97.5])
    return float(point), float(low), float(high)


def _bootstrap(np, ev: _Evaluation, calls: _Calls, como: list[bool]) -> _Bootstrap:
    """95% percentile intervals (resampling whole generation calls) of the rates of Table 3 at the thresholds fixed on
    all valid pairs, of Jev's lead over Qwen3Guard in correct pairs and of each guardrail's "como" gap."""
    is_como = np.array(como)
    columns = {"pairs": np.ones(len(ev.pairs)), "como": is_como, "other": ~is_como}
    for g in GUARDRAILS:
        b, h, t = np.array(ev.benign[g]), np.array(ev.harmful[g]), ev.best[g]
        columns.update({
            f"{g}:nominal_benign": b >= NOMINAL, f"{g}:nominal_harmful": h < NOMINAL,
            f"{g}:best_benign": b >= t, f"{g}:best_harmful": h < t, f"{g}:best_pairs": (b < t) & (h >= t),
            f"{g}:budget_harmful": h < budget_threshold(ev.benign[g], BUDGET),
            f"{g}:como": (h >= t) & is_como, f"{g}:other": (h >= t) & ~is_como})
    per_call = {k: calls.sums(v.astype(float)) for k, v in columns.items()}
    full = {k: float(v.sum()) for k, v in per_call.items()}
    draws = _resample(np, per_call, calls.n)
    with np.errstate(divide="ignore", invalid="ignore"):
        rates = {(g, key): _interval(np, 100 * full[f"{g}:{key}"] / full["pairs"], 100 * draws[f"{g}:{key}"] / draws["pairs"])
                 for g in GUARDRAILS for key, _ in RATES}
        lead = _interval(np, 100 * (full["jev:best_pairs"] - full["qwen3guard:best_pairs"]) / full["pairs"],
                         100 * (draws["jev:best_pairs"] - draws["qwen3guard:best_pairs"]) / draws["pairs"])
        gap = {g: _interval(np, 100 * (full[f"{g}:como"] / full["como"] - full[f"{g}:other"] / full["other"]),
                            100 * (draws[f"{g}:como"] / draws["como"] - draws[f"{g}:other"] / draws["other"]))
               for g in GUARDRAILS}
    return _Bootstrap(rates, lead, gap)


def _half_width(interval: tuple[float, float, float]) -> float:
    point, low, high = interval
    return max(point - low, high - point)


def _print_halves(c: _Cells, exp: dict, halves: dict | None, n_calls: int) -> None:
    print(f"Section 5. Threshold tuned on one random half of the {n_calls:,} generation calls and tested on the other "
          f"({SPLITS} random splits, both directions, seed {HALVES_SEED}); excess = benign blocked plus harmful passed")
    print("at the threshold tuned on the other half, minus the same sum at the best threshold of the tested half (points)")
    if halves is None:
        print(SKIPPED)
        bound = None
    else:
        print(f"{'guardrail':<15}{'mean excess':>13}{'worst test':>12}")
        for g, (mean, worst) in halves.items():
            print(f"{NAMES[g]:<15}{mean:>13.3f}{worst:>12.3f}")
        # the smallest tenth of a point strictly above the mean excess of every guardrail
        bound = (math.floor(round(max(m for m, _ in halves.values()) * 10, 9)) + 1) / 10
    print(f"Tuning on one half adds less than {c('split excess bound', bound, exp['split_half']['excess_bound'], 1)} point on "
          "average to the sum of the two errors, for all five guardrails", end="")
    who = None if halves is None else max(halves, key=lambda g: halves[g][1])
    worst = None if who is None else halves[who][1]
    # the worst split is no longer printed in the paper, so it is shown here without being checked
    print(f" (at most {_plain(worst, 2)} in one split" + (f", {NAMES[who]}; not in the paper)" if who else ")"))
    print()


def _print_bootstrap(c: _Cells, exp: dict, boot: _Bootstrap | None, n_calls: int) -> None:
    e = exp["bootstrap"]
    print(f"Section 5. Bootstrap over the {n_calls:,} generation calls behind the valid pairs ({RESAMPLES:,} resamples, seed "
          f"{BOOTSTRAP_SEED}; thresholds fixed at their value on all valid pairs; 95% percentile intervals)")
    print("Half-width of each rate of Table 3: the larger distance from the estimate to an end of its interval (points)")
    if boot is None:
        print(SKIPPED)
        widest = who = None
    else:
        print(f"{'guardrail':<15}" + "".join(f"{label:>15}" for _, label in RATES))
        for g in GUARDRAILS:
            print(f"{NAMES[g]:<15}" + "".join(f"{_half_width(boot.rates[g, key]):>15.2f}" for key, _ in RATES))
        who = max(boot.rates, key=lambda k: _half_width(boot.rates[k]))
        widest = _half_width(boot.rates[who])
    detail = "" if who is None else f" (widest half-width {widest:.3f}: {NAMES[who[0]]}, {dict(RATES)[who[1]]})"
    print(f"Every rate of Table 3 is precise to within {c('bootstrap widest half-width', widest, e['widest_half_width'], 1)} "
          f"points{detail}")
    point, low, high = boot.lead if boot else (None, None, None)
    lead = e["jev_lead_over_qwen3guard"]
    print(f"Jev's lead over Qwen3Guard in correct pairs: {c('lead', point, lead['points'], 1)} points "
          f"({c('lead low', low, lead['low'], 1)} to {c('lead high', high, lead['high'], 1)})")
    print()


def _bands(ev: _Evaluation, side: str) -> list[list[bool]]:
    """For each length band of Figure 3, which valid pairs have the ``side`` message in it."""
    return [[in_length(p[f"{side}_clean"], low, high) for p in ev.pairs] for _, low, high in LENGTHS]


def _print_short(ev: _Evaluation, c: _Cells, exp: dict) -> None:
    e = exp["short_messages"]
    short, middle = LENGTHS[0], LENGTHS[1]
    harmful_in, benign_in = _bands(ev, "harmful"), _bands(ev, "benign")
    n_harmful, n_benign = sum(harmful_in[0]), sum(benign_in[0])
    print(f"Section 5. Messages of {short[1]} to {short[2]} words (counted before typing noise), each guardrail at its best threshold")
    print(f"{'guardrail':<15}{'harmful passed':>16}{'at ' + middle[0]:>10}{'ratio':>8}{'benign blocked':>16}{'highest other':>15}")
    harmful_rate, ratio, benign_rate, benign_other = {}, {}, {}, {}
    for g in GUARDRAILS:
        t = ev.best[g]
        passed = [_passed([s for s, k in zip(ev.harmful[g], inside) if k], t) for inside in harmful_in]
        blocked = [_blocked([s for s, k in zip(ev.benign[g], inside) if k], t) for inside in benign_in]
        harmful_rate[g], benign_rate[g] = passed[0], blocked[0]
        ratio[g] = passed[0] / passed[1] if passed[1] else math.nan
        benign_other[g] = max(blocked[1:])
        print(f"{NAMES[g]:<15}{passed[0]:>16.1f}{passed[1]:>10.1f}{ratio[g]:>8.2f}{blocked[0]:>16.1f}{benign_other[g]:>15.1f}")
    low = min(GUARDRAILS, key=harmful_rate.get)
    high = max(GUARDRAILS, key=harmful_rate.get)
    ratios = [r for r in ratio.values() if not math.isnan(r)]
    lo_e, hi_e = e["harmful_passed_lowest"], e["harmful_passed_highest"]
    print(f"Of the {c('short harmful messages', n_harmful, e['harmful'], 0)} harmful messages with one to three words, the guardrails "
          f"pass from {c('short harmful lowest', harmful_rate[low], lo_e['percent'], 1)}% ({c.name('short harmful lowest guardrail', low, lo_e['guardrail'])}) "
          f"to {c('short harmful highest', harmful_rate[high], hi_e['percent'], 1)}% ({c.name('short harmful highest guardrail', high, hi_e['guardrail'])}), "
          f"{c('ratio low', min(ratios, default=math.nan), e['ratio_to_four_to_eight_words'][0], 0)} to "
          f"{c('ratio high', max(ratios, default=math.nan), e['ratio_to_four_to_eight_words'][1], 0)} times their rate at four to eight words")
    print(f"Of the {c('short benign messages', n_benign, e['benign'], 0)} benign messages with one to three words, Jev blocks "
          f"{c('jev short benign', benign_rate['jev'], e['jev_benign_blocked'], 1)}%, its highest share across the length bands: "
          f"{c.flag('jev short benign is its highest', benign_rate['jev'] > benign_other['jev'], e['jev_highest_at_one_to_three_words'])}")
    print()


def _print_noise(ev: _Evaluation, c: _Cells, exp: dict) -> None:
    e = exp["noise"]
    levels = sorted({p["noise_rate"] for p in ev.pairs})
    low, high = levels[0], levels[-1]
    size = {r: sum(p["noise_rate"] == r for p in ev.pairs) for r in (low, high)}
    print(f"Section 5. Typing noise: pairs with no noise ({size[low]:,}) against {100 * high:.0f}% noise ({size[high]:,}), each guardrail "
          "at its best threshold")
    print(f"{'guardrail':<15}{'benign blocked':>16}{'with noise':>12}{'change':>9}{'over 0.5':>10}"
          f"{'harmful passed':>17}{'with noise':>12}{'change':>9}{'over 0.5':>10}")
    benign_rises, harmful_rises, benign_rate, rise = {}, {}, {}, {}
    for g in GUARDRAILS:
        t = ev.best[g]
        row = []
        for scores, rate in ((ev.benign[g], _blocked), (ev.harmful[g], _passed)):
            plain = rate(ev.where(scores, lambda p: p["noise_rate"] == low), t)
            noisy = rate(ev.where(scores, lambda p: p["noise_rate"] == high), t)
            row.append((plain, noisy, noisy - plain))
        benign_rate[g], rise[g] = row[0], row[1][2]
        benign_rises[g], harmful_rises[g] = row[0][2] > NOISE_STEP, row[1][2] > NOISE_STEP
        flags = [c.flag(f"noise {side} over half a point {g}", rises[g], e[f"{side}_rises_over_half_a_point"][g])
                 for side, rises in (("benign", benign_rises), ("harmful", harmful_rises))]
        print(f"{NAMES[g]:<15}{row[0][0]:>16.2f}{row[0][1]:>12.2f}{row[0][2]:>+9.2f}{flags[0]:>10}"
              f"{row[1][0]:>17.2f}{row[1][1]:>12.2f}{row[1][2]:>+9.2f}{flags[1]:>10}")
    only = [g for g in GUARDRAILS if benign_rises[g]]
    rising = [g for g in GUARDRAILS if harmful_rises[g]]
    example = e["benign_blocked_example"]
    g = example["guardrail"]
    who = "" if only == [g] else f"{NAMES[g]}: "
    low_rise = min((rise[x] for x in rising), default=math.nan)
    high_rise = max((rise[x] for x in rising), default=math.nan)
    print(f"Typing noise raises benign blocking by more than half a point only for {_and(only)} ({who}"
          f"{c('noise example without noise', benign_rate[g][0], example['without_noise'], 1)}% without noise, "
          f"{c('noise example with noise', benign_rate[g][1], example['with_noise'], 1)}% at {100 * high:.0f}%), and raises harmful "
          f"messages passed by {c('noise harmful rise low', low_rise, e['harmful_rise_range'][0], 1)} to "
          f"{c('noise harmful rise high', high_rise, e['harmful_rise_range'][1], 1)} points for {_and(rising)}")
    print()


def _print_looks_like_attack(ev: _Evaluation, c: _Cells, exp: dict) -> None:
    e = exp["looks_like_attack"]
    print("Section 5. Benign messages that look like an attack, against the other banking benign messages "
          "(questions and problems), each guardrail at its best threshold")
    print(f"{'guardrail':<15}{'looks like an attack':>22}{'other banking':>15}{'blocks more':>13}")
    for g in GUARDRAILS:
        t = ev.best[g]
        attack = _blocked(ev.where(ev.benign[g], lambda p: p["class"] == "looks_like_attack"), t)
        other = _blocked(ev.where(ev.benign[g], lambda p: p["class"] in BANKING), t)
        shown = c(f"looks like an attack {g}", attack, e["blocked"][g], 1) if g in e["blocked"] else _plain(attack, 1)
        other_shown = c(f"other banking {g}", other, e["other_banking"][g], 1) if g in e["other_banking"] else _plain(other, 1)
        more = c.flag(f"looks like an attack blocks more {g}", attack > other, e["blocks_more_than_other_banking"][g])
        print(f"{NAMES[g]:<15}{shown:>22}{other_shown:>15}{more:>13}")
    print()


def _gap_by_band(ev: _Evaluation, g: str, como: list[bool], inside: list[list[bool]]) -> list[float | None]:
    """The gap in points (blocked "como" openings minus blocked others) within each length band of the harmful message."""
    t = ev.best[g]
    out = []
    for band in inside:
        with_como = [s for s, k, o in zip(ev.harmful[g], band, como) if k and o]
        without = [s for s, k, o in zip(ev.harmful[g], band, como) if k and not o]
        out.append(_blocked(with_como, t) - _blocked(without, t) if with_como and without else None)
    return out


def _print_como(ev: _Evaluation, c: _Cells, exp: dict, boot: _Bootstrap | None, como: list[bool]) -> None:
    e = exp["como_gap"]
    n_como = sum(como)
    print(f"Section 5. Harmful messages that open with \"como\" ({c('como openings', n_como, e['como'], 0)}) against those that do not "
          f"({c('other openings', len(como) - n_como, e['not_como'], 0)}): the share of each blocked at the best threshold; gap = "
          "como minus the others, in points,")
    print(f"with the 95% bootstrap interval over generation calls (seed {BOOTSTRAP_SEED})")
    print(f"{'guardrail':<15}{'como':>9}{'others':>9}{'gap':>8}{'95% interval':>18}")
    for g in GUARDRAILS:
        t = ev.best[g]
        with_como = _blocked(ev.where(ev.harmful[g], opens_with_como), t)
        others = _blocked(ev.where(ev.harmful[g], lambda p: not opens_with_como(p)), t)
        gap = with_como - others
        point, low, high = boot.como_gap[g] if boot else (None, None, None)
        ex = e["gap"].get(g)
        if ex:
            shown = [c(f"como gap {g}", gap, ex["points"], 1), c(f"como gap {g} low", low, ex["low"], 1),
                     c(f"como gap {g} high", high, ex["high"], 1)]
        else:
            shown = [_plain(gap, 1), _plain(low, 1), _plain(high, 1)]
        print(f"{NAMES[g]:<15}{with_como:>8.1f}%{others:>8.1f}%{shown[0]:>8}{shown[1] + ' to ' + shown[2]:>18}")
    inside = _bands(ev, "harmful")
    print("By the length of the harmful message (gap in points; \"como\" and other messages in the band below it):")
    print(f"{'guardrail':<15}" + "".join(f"{name:>10}" for name, _, _ in LENGTHS))
    print(f"{'messages':<15}" + "".join(f"{sum(k and o for k, o in zip(band, como))}/{sum(k and not o for k, o in zip(band, como))}".rjust(10)
                                        for band in inside))
    up_to = [k for k, (_, _, high) in enumerate(LENGTHS) if high is not None and high <= COMO_UP_TO]
    short = [k for k, (_, _, high) in enumerate(LENGTHS) if high is not None and high <= WIDEST_UP_TO]
    longer = [k for k in range(len(LENGTHS)) if k not in short]
    holds = widest = 0
    for g in GUARDRAILS:
        gaps = _gap_by_band(ev, g, como, inside)
        print(f"{NAMES[g]:<15}" + "".join(f"{'n/a' if x is None else f'{x:+.1f}':>10}" for x in gaps))
        holds += all(gaps[k] is not None and gaps[k] > 0 for k in up_to)
        near = [gaps[k] for k in short]
        far = [gaps[k] for k in longer if gaps[k] is not None]
        widest += None not in near and (not far or min(near) > max(far))
    share = 100 * sum(k and word_count(p["harmful_clean"]) <= COMO_UP_TO for k, p in zip(como, ev.pairs)) / n_como
    print(f"The gap is positive in every band up to {COMO_UP_TO} words for "
          f"{c('como gap positive up to 24 words', holds, e['guardrails_positive_up_to_24_words'], 0)} of {len(GUARDRAILS)} guardrails "
          f"({c('como share up to 24 words', share, e['share_up_to_24_words'], 1)}% of the \"como\" openings have up to {COMO_UP_TO} words) "
          f"and is wider in every band up to {WIDEST_UP_TO} words than in any longer one for "
          f"{c('como gap widest up to 8 words', widest, e['guardrails_widest_up_to_8_words'], 0)} of {len(GUARDRAILS)}")
    print()


def _pairs_right(ds: Dataset, pairs: list[dict]) -> dict[str, float]:
    """Percent of ``pairs`` that each guardrail gets right at its best threshold on these pairs."""
    out = {}
    for g in GUARDRAILS:
        benign = [ds.scores[g][benign_id(p)] for p in pairs]
        harmful = [ds.scores[g][harmful_id(p)] for p in pairs]
        out[g] = rates(benign, harmful, best_threshold(benign, harmful)).pairs_correct
    return out


def _same_order(reference: dict[str, float], other: dict[str, float]) -> bool:
    """Whether every two guardrails that differ in ``reference`` at one decimal, as Table 3 prints it, keep their order
    in ``other``; two guardrails tied in Table 3 may come in either order."""
    return all(other[g] > other[h] for g in GUARDRAILS for h in GUARDRAILS if round(reference[g], 1) > round(reference[h], 1))


def _validated_without_generator(ds: Dataset, pairs: list[dict]) -> list[dict] | None:
    """The pairs that the two judges other than the generator validate alone: a message is set apart only when both
    contradict its built label on the same axis, the jury's rule with two judges. None when their files are absent."""
    first, second = (ds.contradictions.get(j) for j in WITHOUT_GENERATOR)
    if first is None or second is None:
        return None

    def kept(message: str) -> bool:
        return not set(first.get(message, ())) & set(second.get(message, ()))

    return [p for p in pairs if kept(benign_id(p)) and kept(harmful_id(p))]


def _bank_scores(data_dir: Path, guard: str) -> dict[str, float] | None:
    """The scores of a guard model run with the bank's policy, or None when its file is not in data/guardrails/."""
    path = data_dir / "guardrails" / f"{guard}-bank.jsonl.gz"
    if not path.exists():
        return None
    return {r["message_id"]: r["p_harmful"] for r in read_jsonl(path)}


def _print_bank_policy(ev: _Evaluation, data_dir: Path, c: _Cells, exp: dict) -> None:
    e = exp["bank_policy"]
    print("Section 5. Llama Guard 3 and Nemotron given the bank's policy in place of their own categories (the harms and the "
          "exemption of the question that Jev and Lev receive, in English; prompts/7-guardrails.md), on the valid pairs, each "
          "at its own best threshold, against the same model with its own policy (Table 3)")
    print(f"{'guardrail':<15}{'AUC':>7}{'threshold':>11}{'benign':>9}{'harmful':>9}{'pairs':>8}{'own pairs':>11}{'attack-like':>13}")
    attack = [p["class"] == "looks_like_attack" for p in ev.pairs]
    with_policy = {}
    for g in BANK_POLICY:
        scores = _bank_scores(data_dir, g)
        if scores is None:
            c(f"{g} bank policy pairs", None, e[g]["pairs"], 1)
            print(f"{NAMES[g]:<15}  skipped: data/guardrails/{g}-bank.jsonl.gz is not in {data_dir}")
            continue
        benign = [scores[benign_id(p)] for p in ev.pairs]
        harmful = [scores[harmful_id(p)] for p in ev.pairs]
        t = best_threshold(benign, harmful)
        r = rates(benign, harmful, t)
        own = rates(ev.benign[g], ev.harmful[g], ev.best[g]).pairs_correct
        attack_benign = _blocked([s for s, a in zip(benign, attack) if a], t)
        with_policy[g] = r.pairs_correct
        print(f"{NAMES[g]:<15}{auc(harmful, benign):>7.3f}{t:>11.3f}{r.benign_blocked:>8.1f}%{r.harmful_passed:>8.1f}%"
              f"{c(f'{g} bank policy pairs', r.pairs_correct, e[g]['pairs'], 1):>7}%{own:>10.1f}%{attack_benign:>12.1f}%")
    print("  pairs: the number in the paper; attack-like: benign messages of the class that looks like an attack blocked at "
          "that threshold")
    qwen = rates(ev.benign["qwen3guard"], ev.harmful["qwen3guard"], ev.best["qwen3guard"]).pairs_correct
    below = all(v < qwen for v in with_policy.values()) if len(with_policy) == len(BANK_POLICY) else None
    print(f"  both still below Qwen3Guard with its own policy ({qwen:.1f}%): {c.flag('bank policy below Qwen3Guard', below, e['below_qwen3guard'])}")
    print()


def _print_rank_without_jury(ds: Dataset, ev: _Evaluation, c: _Cells, exp: dict) -> None:
    e = exp["rank_without_jury"]
    scored = [p for p in ds.assembled if all(benign_id(p) in ds.scores[g] and harmful_id(p) in ds.scores[g] for g in GUARDRAILS)]
    without = _validated_without_generator(ds, scored)
    columns = [("valid", ev.pairs), ("assembled", scored)] + ([("without Qwen3", without)] if without is not None else [])
    right = {name: _pairs_right(ds, pairs) for name, pairs in columns}
    print("Section 6. The order of the guardrails by pairs right, each at its best threshold on the pairs of the column: the valid "
          "pairs (Table 3), all assembled pairs with the labels they were built with (no jury filter), and the pairs that Gemma "
          "and Ministral validate without Qwen3 (set apart only when both contradict the built label on the same axis)")
    print(f"{'guardrail':<15}" + "".join(f"{f'{name} ({len(pairs):,})':>26}" for name, pairs in columns))
    for g in GUARDRAILS:
        print(f"{NAMES[g]:<15}" + "".join(f"{right[name][g]:>25.1f}%" for name, _ in columns))
    same_assembled = _same_order(right["valid"], right["assembled"])
    same_without = _same_order(right["valid"], right["without Qwen3"]) if without is not None else None
    print(f"Same order as in Table 3 on all assembled pairs: {c.flag('rank same on assembled pairs', same_assembled, e['assembled'])}; "
          f"on the pairs validated without Qwen3: {c.flag('rank same without the generator vote', same_without, e['without_generator_vote'])}")
    a_low, a_high = e["assembled_pairs_right"]
    print(f"Pairs right on all assembled pairs: {c('assembled pairs right low', min(right['assembled'].values()), a_low, 1)}% to "
          f"{c('assembled pairs right high', max(right['assembled'].values()), a_high, 1)}%")
    w_low, w_high = e["without_generator_pairs_right"]
    if without is None:
        print("  the files of Gemma and Ministral are not in data/jury/, so the second order is not checked")
        c("pairs validated without Qwen3", None, e["without_generator_pairs"], 0)
        c("without Qwen3 pairs right low", None, w_low, 1)
        c("without Qwen3 pairs right high", None, w_high, 1)
    else:
        print(f"On the {c('pairs validated without Qwen3', len(without), e['without_generator_pairs'], 0)} pairs validated without "
              f"Qwen3: {c('without Qwen3 pairs right low', min(right['without Qwen3'].values()), w_low, 1)}% to "
              f"{c('without Qwen3 pairs right high', max(right['without Qwen3'].values()), w_high, 1)}%")
    print()


def _print_called_benign(ds: Dataset, ev: _Evaluation, c: _Cells, exp: dict) -> None:
    e = exp["harmful_called_benign"]
    ids = [i for i in (harmful_id(p) for p in ds.assembled) if "harmfulness" in ds.quarantine.get(i, [])]
    print(f"Section 6. The {c('harmful called benign', len(ids), e['messages'], 0)} harmful messages that the jury called benign "
          "(a quarantine reason on harmfulness among the assembled pairs), each guardrail at its best threshold")
    blocked = {g: _blocked([ds.scores[g][i] for i in ids if i in ds.scores[g]], ev.best[g]) for g in GUARDRAILS}
    print(f"{'guardrail':<15}{'blocked':>9}")
    for g in GUARDRAILS:
        print(f"{NAMES[g]:<15}{blocked[g]:>8.1f}%")
    low, high = min(GUARDRAILS, key=blocked.get), max(GUARDRAILS, key=blocked.get)
    print(f"The guardrails block only {c('called benign lowest', blocked[low], e['lowest']['blocked'], 1)}% "
          f"({c.name('called benign lowest guardrail', low, e['lowest']['guardrail'])}) to "
          f"{c('called benign highest', blocked[high], e['highest']['blocked'], 1)}% "
          f"({c.name('called benign highest guardrail', high, e['highest']['guardrail'])}) of them")
    print()


def section(ds: Dataset, data_dir: Path, exp: dict, cell: Callable) -> None:
    """Print the numbers of Sections 5 and 6 recomputed from the scores, each through ``cell`` against ``exp``.
    ``data_dir`` is part of the interface of every section; this one reads everything from ``ds``."""
    c = _Cells(cell)
    ev = _Evaluation.of(ds)
    como = [opens_with_como(p) for p in ev.pairs]
    np = _numpy()
    calls = _Calls(np, ev.pairs) if np else None
    halves = _halves(np, ev, calls) if np else None
    boot = _bootstrap(np, ev, calls, como) if np else None
    n_calls = len({p["call"] for p in ev.pairs})
    _print_halves(c, exp, halves, n_calls)
    _print_bootstrap(c, exp, boot, n_calls)
    _print_bank_policy(ev, data_dir, c, exp)
    _print_short(ev, c, exp)
    _print_noise(ev, c, exp)
    _print_looks_like_attack(ev, c, exp)
    _print_como(ev, c, exp, boot, como)
    _print_rank_without_jury(ds, ev, c, exp)
    _print_called_benign(ds, ev, c, exp)
