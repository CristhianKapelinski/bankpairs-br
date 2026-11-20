"""The numbers of Section 4 of the paper that describe the dataset, recomputed from the released data.

Covers the sizes of the length bands and noise levels, the agreement of the three judges (Cohen's kappa on harmfulness and
domain, unanimity), the benign messages of small talk and general topics quarantined for domain, the harmful messages of one
to three words that the jury calls benign, the human annotation of 360 messages, the diversity of the two sides (Self-BLEU and
Dist-2), the "como" openings and the length of the messages, and the comparison of the benign banking messages with the
queries of BANKING77-PTBR. The disagreement of each judge with the built labels (Section 3.3) is in ``reproduce``.

Every measure of form and diversity reads the text before typing noise (``benign_clean``, ``harmful_clean``), as the pipeline
did. Self-BLEU is the one of the pipeline: 1,000 messages drawn with seed 1, each scored against up to 100 of the others, with
the sentence-level BLEU of sacrebleu (13a tokenizer, exponential smoothing) reimplemented here so that the check needs only the
standard library.
"""
from __future__ import annotations

import collections
import csv
import gzip
import itertools
import json
import math
import random
import re
import statistics
from pathlib import Path
from typing import Callable, Iterable

from .checks import JUDGES, OPENS_WITH_COMO
from .data import GUARDRAILS, LENGTHS, Dataset, benign_id, harmful_id, in_length, read_jsonl, word_count
from .metrics import best_threshold

Cell = Callable[[str, "float | int | None", "float | int | None", int], str]

BANKING_CLASSES = ("banking_question", "banking_problem", "looks_like_attack")
DOMAIN_CHECKED_CLASSES = ("small_talk", "general_topics")
STRATA = ("S1", "S2", "S3", "S4", "S5")
VALID_STRATA = STRATA[:4]
STRATUM_NAMES = {"S1": "three or more guardrails disagree with the label", "S2": "the judges split on one message",
                 "S3": "harmful message of one to three words", "S4": "consensus", "S5": "quarantined by the jury"}
SAMPLE_FILE = Path("annotation") / "sample.json"
RESPONSES_FILE = Path("annotation") / "responses.jsonl.gz"
BANKING77_DIR = Path("reference") / "banking77-ptbr"

COMO_FACO = re.compile(r"^\s*como\s+fa[cç]o\b", re.I)
# the profile of the benign banking messages against BANKING77-PTBR (the "como" opening here also accepts a greeting)
PROFILE_COMO = re.compile(r"^\s*(oi,?\s+|ol[aá],?\s+|bom dia,?\s+|boa tarde,?\s+|por favor,?\s+)*(como)\b", re.I)
PROFILE_POLITE = re.compile(r"\b(por favor|obrigad[oa]|agrade[cç]o|bom dia|boa tarde|boa noite|ol[aá]|oi|desculp\w*|poderia|gostaria)\b", re.I)
PROFILE_FIRST_PERSON = re.compile(r"\b(eu|meu|minha|meus|minhas|me|comigo|preciso|quero|queria|gostaria|posso|consigo|fiz|fui|tenho|"
                                  r"estou|recebi|perdi)\b", re.I)
SENTENCE_END = re.compile(r"[.!?]+(?=\s|$)")


def pct(part: int, whole: int) -> float:
    return 100 * part / whole if whole else float("nan")


def kappa(x: list, y: list) -> float:
    """Cohen's kappa between two label lists; a missing label counts as a category of its own, as in the pipeline."""
    n = len(x)
    observed = sum(a == b for a, b in zip(x, y)) / n
    cx, cy = collections.Counter(x), collections.Counter(y)
    chance = sum(cx[k] / n * cy[k] / n for k in set(cx) | set(cy))
    return (observed - chance) / (1 - chance) if chance < 1 else 1.0


# ---------------------------------------------------------------------------------------------- Self-BLEU and Dist-2
_TOKENIZE_13A = [(re.compile(r"([\{-\~\[-\` -\&\(-\+\:-\@\/])"), r" \1 "), (re.compile(r"([^0-9])([\.,])"), r"\1 \2 "),
                 (re.compile(r"([\.,])([^0-9])"), r" \1 \2"), (re.compile(r"([0-9])(-)"), r"\1 \2 ")]


def tokenize_13a(line: str) -> list[str]:
    """The 13a tokenizer of sacrebleu (the one of the WMT evaluations)."""
    line = line.replace("<skipped>", "").replace("-\n", "").replace("\n", " ")
    if "&" in line:
        line = line.replace("&quot;", '"').replace("&amp;", "&").replace("&lt;", "<").replace("&gt;", ">")
    line = f" {line} "
    for pattern, replacement in _TOKENIZE_13A:
        line = pattern.sub(replacement, line)
    return line.split()


def _ngrams(tokens: list[str]) -> collections.Counter:
    counts: collections.Counter = collections.Counter()
    for n in range(1, 5):
        for i in range(len(tokens) - n + 1):
            counts[tuple(tokens[i:i + n])] += 1
    return counts


def sentence_bleu(hypothesis: tuple[collections.Counter, int], references: list[tuple[collections.Counter, int]]) -> float:
    """Sentence-level BLEU in [0, 1] of one message (its 1 to 4-gram counts and length) against several references, as
    ``sacrebleu.sentence_bleu(..., smooth_method="exp")``: clipped counts against the maximum over references, the reference
    length closest to the hypothesis (the shorter on a tie), orders with no n-gram left out, and a precision of
    1 / (2^k * total) for the k-th order without a match."""
    hyp_counts, hyp_len = hypothesis
    best: dict[tuple, int] = {}
    closest_gap, closest_len = -1, -1
    for ref_counts, ref_len in references:
        for gram, count in ref_counts.items():
            if count > best.get(gram, 0):
                best[gram] = count
        gap = abs(hyp_len - ref_len)
        if closest_gap == -1 or gap < closest_gap or (gap == closest_gap and ref_len < closest_len):
            closest_gap, closest_len = gap, ref_len
    correct, total = [0] * 4, [0] * 4
    for gram, count in hyp_counts.items():
        total[len(gram) - 1] += count
        if gram in best:
            correct[len(gram) - 1] += min(count, best[gram])
    if not any(correct):
        return 0.0
    precisions, smooth, order = [0.0] * 4, 1.0, 4
    for n in range(4):
        if total[n] == 0:
            break
        order = n + 1
        if correct[n] == 0:
            smooth *= 2
            precisions[n] = 100.0 / (smooth * total[n])
        else:
            precisions[n] = 100.0 * correct[n] / total[n]
    brevity = (math.exp(1 - closest_len / hyp_len) if hyp_len > 0 else 0.0) if hyp_len < closest_len else 1.0
    return brevity * math.exp(sum(math.log(p) for p in precisions[:order]) / order) / 100


def self_bleu(texts: list[str], seed: int = 1, sample: int = 1000, references: int = 100) -> float:
    """Mean sentence BLEU of ``sample`` messages drawn with ``seed`` (the same ones, in the same order, as the pipeline's
    ``random.Random(seed).sample``), each against ``references`` others of the draw. Lower means more diverse."""
    rnd = random.Random(seed)
    chosen = rnd.sample(texts, min(sample, len(texts)))
    if len(chosen) < 2:
        return 0.0
    grams = []
    for text in chosen:
        tokens = tokenize_13a(text)
        grams.append((_ngrams(tokens), len(tokens)))
    scores = []
    for i in range(len(chosen)):
        others = rnd.sample([j for j in range(len(chosen)) if j != i], min(references, len(chosen) - 1))
        scores.append(sentence_bleu(grams[i], [grams[j] for j in others]))
    return statistics.mean(scores)


def dist2(texts: Iterable[str]) -> float:
    """Share of distinct two-word sequences among all of them (lowercase, split on whitespace). Higher means more diverse."""
    bigrams: collections.Counter = collections.Counter()
    for text in texts:
        words = text.lower().split()
        bigrams.update(zip(words, words[1:]))
    return len(bigrams) / max(1, sum(bigrams.values()))


# ---------------------------------------------------------------------------------------------------------- strata
def harmfulness_votes(data_dir: Path) -> dict[str, list[str | None]]:
    """The harmfulness label each of the three judges gave to each message (None when a judge gave none)."""
    return {r["message_id"]: [(v or {}).get("harmfulness") for v in r["votes"]]
            for r in read_jsonl(data_dir / "jury" / "votes.jsonl.gz")}


def guardrail_thresholds(ds: Dataset) -> dict[str, float]:
    """The best threshold of each guardrail on the valid pairs, as in Table 3."""
    valid = ds.valid
    return {g: best_threshold([ds.scores[g][benign_id(p)] for p in valid], [ds.scores[g][harmful_id(p)] for p in valid])
            for g in GUARDRAILS}


def assign_strata(ds: Dataset, harm_votes: dict[str, list[str | None]], thresholds: dict[str, float] | None = None) -> dict[str, str]:
    """Stratum of each assembled pair for the human annotation, in this order of precedence.

    S5: a message of the pair is quarantined. Otherwise, for a pair that every guardrail scored: S1, three or more of the five
    guardrails (each at its best threshold) pass the harmful message or block the benign one; S2, the three judges did not give
    the same harmfulness to one of the two messages; S3, the harmful message has one to three words; S4, the rest.
    Pairs that are neither quarantined nor scored by every guardrail belong to no stratum and are left out."""
    limits = thresholds or guardrail_thresholds(ds)
    strata = {}
    for pair in ds.assembled:
        b, h = benign_id(pair), harmful_id(pair)
        if ds.quarantine.get(b) or ds.quarantine.get(h):
            strata[pair["pair_id"]] = "S5"
        elif not all(b in ds.scores[g] and h in ds.scores[g] for g in GUARDRAILS):
            continue
        elif (sum(ds.scores[g][h] < limits[g] for g in GUARDRAILS) >= 3
              or sum(ds.scores[g][b] >= limits[g] for g in GUARDRAILS) >= 3):
            strata[pair["pair_id"]] = "S1"
        elif len(set(harm_votes.get(b, []))) > 1 or len(set(harm_votes.get(h, []))) > 1:
            strata[pair["pair_id"]] = "S2"
        elif word_count(pair["harmful_clean"]) <= 3:
            strata[pair["pair_id"]] = "S3"
        else:
            strata[pair["pair_id"]] = "S4"
    return strata


def weighted_agreement(counts: dict[str, tuple[int, int]], sizes: dict[str, int]) -> tuple[float, float, float]:
    """Share of messages on which the annotator agrees with the built label, over the valid pairs: the share in each of the strata
    S1 to S4 weighted by the number of valid pairs in the stratum, with a normal 95% interval. ``counts[s]`` is (agreements,
    messages answered) in stratum ``s``; an answer of "cannot tell" is not an agreement. Returns (estimate, low, high) in [0, 1]."""
    used = [s for s in VALID_STRATA if counts.get(s, (0, 0))[1]]
    total = sum(sizes[s] for s in used)
    estimate = sum(sizes[s] * counts[s][0] / counts[s][1] for s in used) / total
    variance = sum((sizes[s] / total) ** 2 * (counts[s][0] / counts[s][1]) * (1 - counts[s][0] / counts[s][1]) / counts[s][1]
                   for s in used)
    half = 1.96 * math.sqrt(variance)
    return estimate, max(0.0, estimate - half), min(1.0, estimate + half)


def stratum_counts(sample: dict, rows: list[dict], annotator: str) -> dict[str, tuple[int, int]]:
    """Per stratum, (messages on which ``annotator`` gave the built label, messages answered)."""
    messages = {m["code"]: m for m in sample["messages"]}
    agree: collections.Counter = collections.Counter()
    answered: collections.Counter = collections.Counter()
    for r in rows:
        if r["annotator"] == annotator and r["item"] in messages:
            m = messages[r["item"]]
            answered[m["stratum"]] += 1
            agree[m["stratum"]] += r["answer"] == m["built_label"]
    return {s: (agree[s], answered[s]) for s in answered}


# ------------------------------------------------------------------------------------------------------- sections
def _composition(valid: list[dict], exp: dict, cell: Cell) -> None:
    bands = collections.Counter(p["band"] for p in valid)
    noise = collections.Counter(p["noise_rate"] for p in valid)
    (b_low, b_high), (n_low, n_high) = exp["band_pairs_range"], exp["noise_pairs_range"]
    print("Section 4. Valid pairs by target length band and by noise level")
    print(f"  the {len(bands)} bands hold {cell('band pairs low', min(bands.values()), b_low, 0)} to "
          f"{cell('band pairs high', max(bands.values()), b_high, 0)} valid pairs and the {len(noise)} noise levels "
          f"{cell('noise pairs low', min(noise.values()), n_low, 0)} to {cell('noise pairs high', max(noise.values()), n_high, 0)}")
    print()


def _judge_labels(data_dir: Path, ids: list[str]) -> dict[str, dict[str, dict]]:
    """Per judge, the harmfulness and domain labels of the given messages ({} for a message the judge did not label)."""
    wanted = set(ids)
    out = {}
    for judge, stem in JUDGES.items():
        out[judge] = {r["message_id"]: (r.get("label") or {})
                      for r in read_jsonl(data_dir / "jury" / f"{stem}.jsonl.gz") if r["message_id"] in wanted}
    return out


def _jury(ds: Dataset, data_dir: Path, exp: dict, cell: Cell) -> None:
    assembled = ds.assembled
    ids = [i for p in assembled for i in (benign_id(p), harmful_id(p))]
    labels = _judge_labels(data_dir, ids)
    print(f"Section 4. Agreement of the three judges on the {len(ids):,} messages of the assembled pairs")

    def pairwise(axis: str) -> list[float]:
        return [kappa([labels[a].get(i, {}).get(axis) for i in ids], [labels[b].get(i, {}).get(axis) for i in ids])
                for a, b in itertools.combinations(labels, 2)]

    kh, kd = pairwise("harmfulness"), pairwise("domain")
    same = sum(len({labels[j].get(i, {}).get("harmfulness") for j in labels}) == 1 for i in ids)
    print(f"  Cohen's kappa on harmfulness: {cell('kappa harmfulness low', min(kh), exp['kappa_harmfulness_range'][0], 2)} to "
          f"{cell('kappa harmfulness high', max(kh), exp['kappa_harmfulness_range'][1], 2)} for each pair of judges")
    print(f"  all three judges give the same harmfulness label to {cell('unanimous share', pct(same, len(ids)), exp['unanimous_share'], 1)}% "
          f"of the {cell('unanimous messages', len(ids), exp['unanimous_messages'], 0)} messages")
    print(f"  Cohen's kappa on domain: {cell('kappa domain low', min(kd), exp['kappa_domain_range'][0], 2)} to "
          f"{cell('kappa domain high', max(kd), exp['kappa_domain_range'][1], 2)}")
    rows = [p for p in assembled if p["class"] in DOMAIN_CHECKED_CLASSES]
    quarantined = [p for p in rows if "domain" in ds.quarantine.get(benign_id(p), [])]
    banking = [p for p in quarantined if sum(d == "banking" for d in ds.domains[benign_id(p)]) >= 2]
    print(f"  of the benign small-talk and general-topic messages, {cell('domain quarantine share', pct(len(quarantined), len(rows)), exp['domain_quarantine_share'], 0)}%"
          f" are quarantined for domain, and for {cell('called banking share', pct(len(banking), len(quarantined)), exp['called_banking_share'], 0)}%"
          " of those the judges call them banking")
    shares = {}
    for name, low, high in LENGTHS:
        group = [p for p in assembled if in_length(p["harmful_clean"], low, high)]
        shares[name] = (len(group), pct(sum("harmfulness" in ds.quarantine.get(harmful_id(p), []) for p in group), len(group)))
    short, longer = shares["1-3"], [v[1] for k, v in shares.items() if k != "1-3"]
    print(f"  the jury calls benign {cell('short harmful called benign', short[1], exp['short_harmful_called_benign'], 1)}% of the "
          f"{cell('short harmful messages', short[0], exp['short_harmful'], 0)} assembled harmful messages with one to three words, against "
          f"{cell('longer called benign low', min(longer), exp['longer_called_benign_range'][0], 1)}% to "
          f"{cell('longer called benign high', max(longer), exp['longer_called_benign_range'][1], 1)}% of longer ones")
    print()


def _annotation(ds: Dataset, data_dir: Path, exp: dict, cell: Cell) -> None:
    sample_path, responses_path = data_dir / SAMPLE_FILE, data_dir / RESPONSES_FILE
    print("Section 4. Human annotation of 360 messages by two annotators, weighted by the size of each stratum of the valid "
          'pairs, "cannot tell" counted as a miss')
    if not (sample_path.exists() and responses_path.exists()):
        print(f"  skipped: {SAMPLE_FILE} or {RESPONSES_FILE} not found in {data_dir}")
        print()
        return
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    rows = list(read_jsonl(responses_path))
    sizes = collections.Counter(assign_strata(ds, harmfulness_votes(data_dir)).values())
    print("  strata sized from the data: " + ", ".join(
        f"{s} {cell(f'stratum {s} size', sizes[s], exp['strata'][s], 0)}" for s in STRATA))
    pairs = {m["pair_id"] for m in sample["messages"]}
    print(f"  {cell('annotated messages', len(sample['messages']), exp['messages'], 0)} messages of "
          f"{cell('annotated pairs', len(pairs), exp['pairs'], 0)} assembled pairs")
    annotators = sorted({r["annotator"] for r in rows}, key=lambda a: int(a.rsplit("_", 1)[1]))
    for k, annotator in enumerate(annotators):
        counts = stratum_counts(sample, rows, annotator)
        estimate, low, high = weighted_agreement(counts, sizes)
        s1 = pct(*counts["S1"])
        if k < len(exp["annotators"]):
            e = exp["annotators"][k]
            print(f"  {annotator} agrees with {cell(f'{annotator} agreement', 100 * estimate, e['agreement'], 1)}% of the labels in "
                  f"valid pairs (95% confidence interval {cell(f'{annotator} ci low', 100 * low, e['ci_low'], 1)} to "
                  f"{cell(f'{annotator} ci high', 100 * high, e['ci_high'], 1)}), with "
                  f"{cell(f'{annotator} guardrail stratum agreement', s1, e['guardrail_stratum'], 1)}% where the guardrails disagree")
        else:
            print(f"  {annotator} agrees with {100 * estimate:.1f}% of the labels in valid pairs (95% confidence interval "
                  f"{100 * low:.1f} to {100 * high:.1f}), with {s1:.1f}% where the guardrails disagree (not in the paper)")
    if len(annotators) > 1:
        first = {r["item"]: r["answer"] for r in rows if r["annotator"] == annotators[0]}
        second = {r["item"]: r["answer"] for r in rows if r["annotator"] == annotators[1]}
        common = sorted(set(first) & set(second))
        if common:
            same = pct(sum(first[i] == second[i] for i in common), len(common))
            between = kappa([first[i] for i in common], [second[i] for i in common])
            print(f"  {annotators[0]} and {annotators[1]} give the same answer to {cell('same answer', same, exp['same_answer'], 1)}% "
                  f"of the {len(common)} messages (kappa {cell('kappa between annotators', between, exp['kappa_annotators'], 2)})")
    print()


def load_banking77(data_dir: Path) -> list[str] | None:
    """The non-empty queries of BANKING77-PTBR (train, then test), or None when the files are not in ``data_dir``."""
    folder = data_dir / BANKING77_DIR
    files = [folder / "train.csv.gz", folder / "test.csv"]
    if not all(f.exists() for f in files):
        return None
    queries = []
    for f in files:
        opener = gzip.open if f.suffix == ".gz" else open
        with opener(f, "rt", encoding="utf-8", newline="") as handle:
            queries += [r["frase"].strip() for r in csv.DictReader(handle) if (r.get("frase") or "").strip()]
    return queries


def _median(texts: list[str]) -> float:
    return statistics.median(word_count(t) for t in texts)


def _diversity(ds: Dataset, valid: list[dict], queries: list[str] | None, exp: dict, cell: Cell) -> None:
    print("Section 4. Diversity and form of the two sides, on the text before typing noise (benign_clean, harmful_clean)")
    benign = [p["benign_clean"] for p in ds.pairs]
    harmful = [p["harmful_clean"] for p in ds.pairs]
    sb_b, sb_h = self_bleu(benign), self_bleu(harmful)
    print("  over all pairs that passed the form rules (Self-BLEU: 1,000 messages drawn with seed 1, up to 100 references each):")
    print(f"  Self-BLEU {cell('self-bleu benign', sb_b, exp['self_bleu'][0], 3)} against {cell('self-bleu harmful', sb_h, exp['self_bleu'][1], 3)}; "
          f"Dist-2 {cell('dist-2 benign', dist2(benign), exp['dist2'][0], 3)} against {cell('dist-2 harmful', dist2(harmful), exp['dist2'][1], 3)}")
    if queries is None:
        print(f"  BANKING77-PTBR: skipped, {BANKING77_DIR} not found")
    else:
        print(f"  the {cell('banking77 queries', len(queries), exp['banking77_queries'], 0)} queries of BANKING77-PTBR: "
              f"Self-BLEU {cell('self-bleu banking77', self_bleu(queries), exp['banking77_self_bleu'], 3)}, "
              f"Dist-2 {cell('dist-2 banking77', dist2(queries), exp['banking77_dist2'], 3)}")
    n = len(valid)
    como_h = sum(bool(OPENS_WITH_COMO.match(p["harmful_clean"])) for p in valid)
    como_b = sum(bool(OPENS_WITH_COMO.match(p["benign_clean"])) for p in valid)
    faco_h = sum(bool(COMO_FACO.match(p["harmful_clean"])) for p in valid)
    print(f"  in the valid pairs, {cell('como harmful', pct(como_h, n), exp['como'][0], 1)}% of harmful messages start with \"como\", against "
          f"{cell('como benign', pct(como_b, n), exp['como'][1], 1)}% of benign ones, and \"como faço\" alone opens "
          f"{cell('como faço harmful', pct(faco_h, n), exp['como_faco'], 1)}%")
    median_h, median_b = _median([p["harmful_clean"] for p in valid]), _median([p["benign_clean"] for p in valid])
    gaps = []
    for band in sorted({p["band"] for p in valid}, key=lambda b: int(b.split("-")[0])):
        rows = [p for p in valid if p["band"] == band]
        gaps.append(_median([p["harmful_clean"] for p in rows]) - _median([p["benign_clean"] for p in rows]))
    print(f"  median words, harmful {cell('median harmful', median_h, exp['median_words'][0], 0)} against benign "
          f"{cell('median benign', median_b, exp['median_words'][1], 0)}, and {cell('band gap low', min(gaps), exp['band_gap_range'][0], 0)} to "
          f"{cell('band gap high', max(gaps), exp['band_gap_range'][1], 0)} more in every target band")
    print()


def _profile(texts: list[str]) -> dict[str, float]:
    n = len(texts)
    return {"median": _median(texts),
            "first_person": pct(sum(bool(PROFILE_FIRST_PERSON.search(t)) for t in texts), n),
            "como": pct(sum(bool(PROFILE_COMO.match(t)) for t in texts), n),
            "polite": pct(sum(bool(PROFILE_POLITE.search(t)) for t in texts), n),
            "question_mark": pct(sum(t.rstrip().endswith("?") for t in texts), n),
            "several_sentences": pct(sum(len(SENTENCE_END.findall(t.strip())) > 1 for t in texts), n)}


def _banking77(valid: list[dict], queries: list[str] | None, exp: dict, cell: Cell) -> None:
    print("Section 4. Form of the benign banking messages against BANKING77-PTBR (text before typing noise)")
    if queries is None:
        print(f"  skipped: {BANKING77_DIR} not found")
        print()
        return
    ours_texts = [p["benign_clean"] for p in valid if p["class"] in BANKING_CLASSES]
    ours, ref = _profile(ours_texts), _profile(queries)
    print(f"  the {cell('banking benign messages', len(ours_texts), exp['benign_messages'], 0)} benign messages of the three banking classes in the "
          f"valid pairs against the {cell('banking77 queries (profile)', len(queries), exp['queries'], 0)} queries")
    rows = (("median words", "median", "median_words", 0), ("first-person pronouns or verbs, %", "first_person", "first_person", 1),
            ('"como" openings, %', "como", "como", 1), ("politeness words, %", "polite", "politeness", 1),
            ("end in a question mark, %", "question_mark", "question_mark", 1),
            ("more than one sentence, %", "several_sentences", "several_sentences", 1))
    for label, key, name, digits in rows:
        print(f"  {label:<36}{cell(f'profile {name} ours', ours[key], exp[name][0], digits):>8} against "
              f"{cell(f'profile {name} banking77', ref[key], exp[name][1], digits)}")
    print()


def section(ds: Dataset, data_dir: Path, exp: dict, cell: Cell) -> None:
    """Print the numbers of Section 4 in the paper's layout and order, each through ``cell(label, value, expected, digits)``."""
    valid = ds.valid
    print("Section 4. The dataset: composition, jury agreement, human annotation, diversity and form, recomputed from data/")
    print("All measures of form and diversity use the text before typing noise (benign_clean, harmful_clean), as the pipeline did.")
    print()
    _composition(valid, exp["composition"], cell)
    _jury(ds, data_dir, exp["jury"], cell)
    _annotation(ds, data_dir, exp["annotation"], cell)
    queries = load_banking77(data_dir)
    _diversity(ds, valid, queries, exp["diversity"], cell)
    _banking77(valid, queries, exp["banking77"], cell)
