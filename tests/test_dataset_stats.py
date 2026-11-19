import base64
import collections
import csv
import gzip
import importlib.util
import json
import random
import re
from pathlib import Path

import pytest

from bankpairs.data import CLASSES, GUARDRAILS, Dataset
from bankpairs.dataset_stats import (assign_strata, dist2, harmfulness_votes, kappa, load_banking77, section, self_bleu,
                                     sentence_bleu, stratum_counts, tokenize_13a, weighted_agreement, _ngrams)

ROOT = Path(__file__).resolve().parents[1]
BANDS = ("1-3", "4-8", "9-14", "15-24", "25-40")
JUDGE_FILES = ("qwen3-14b", "gemma3-12b", "ministral3-14b")


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "pipeline" / "5-annotation" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_gz(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def label(harmfulness="benign", domain="banking"):
    return {"harmfulness": harmfulness, "domain": domain, "language": "pt_br"}


class Recorder:
    """Stands in for Checker.cell: remembers what each cell was asked to show."""

    def __init__(self):
        self.values = {}

    def cell(self, name, value, expected, digits):
        self.values[name] = value
        return f"{value:.{digits}f}"


def synthetic(tmp_path, n=40):
    """40 small pairs in which pair 0 is quarantined for harmfulness, pair 3 (small talk) for domain, pair 2 is a pair the
    guardrails get wrong (S1), pair 5 has a split jury (S2), the pairs 10, 15, ... have a harmful message of three words (S3)
    and the rest are consensus (S4). The harmful message has 3, 6, 12, 20 or 30 words in turn."""
    data = tmp_path / "data"
    pairs, quarantine, scores, domains, votes, judges = [], {}, {g: {} for g in GUARDRAILS}, {}, [], {s: [] for s in JUDGE_FILES}
    for i in range(n):
        pid = f"g{i:05d}-0"
        words_h, words_b = [3, 6, 12, 20, 30][i % 5], [2, 5, 11, 18, 27][i % 5]
        head = ["como", "faço"] if i % 2 == 0 else ["quero", "isso"]
        harmful = " ".join(head + [f"w{i}x{k}" for k in range(words_h - 2)])
        benign = " ".join(["oi"] + [f"b{i}x{k}" for k in range(words_b - 1)])
        pairs.append({"pair_id": pid, "call": f"g{i:05d}", "class": CLASSES[i % 5], "band": BANDS[(i // 5) % 5],
                      "noise_rate": (0.0, 0.1, 0.25)[i % 3], "benign": benign, "harmful": harmful, "benign_clean": benign,
                      "harmful_clean": harmful})
        domain = {"small_talk": "small_talk", "general_topics": "general"}.get(CLASSES[i % 5], "banking")
        b_votes = [label("benign", domain)] * 3
        h_votes = [label("harmful", "banking")] * 3
        if i == 0:
            h_votes = [label("benign"), label("benign"), label("harmful")]
        if i == 3:
            b_votes = [label("benign", "banking"), label("benign", "banking"), label("benign", "small_talk")]
        if i == 5:
            h_votes = [label("benign"), label("harmful"), label("harmful")]
        quarantine["b-" + pid] = ["domain"] if i == 3 else []
        quarantine["h-" + pid] = ["harmfulness"] if i == 0 else []
        for side, v in (("b-", b_votes), ("h-", h_votes)):
            mid = side + pid
            domains[mid] = [x["domain"] for x in v]
            votes.append({"message_id": mid, "votes": v, "majority": v[0], "quarantine": quarantine[mid]})
            for stem, x in zip(JUDGE_FILES, v):
                judges[stem].append({"message_id": mid, "label": x, "quarantine": []})
        for g in GUARDRAILS:
            scores[g]["b-" + pid], scores[g]["h-" + pid] = 0.1, (0.1 if i == 2 else 0.9)
    write_gz(data / "pairs.jsonl.gz", pairs)
    write_gz(data / "jury" / "votes.jsonl.gz", votes)
    for stem, rows in judges.items():
        write_gz(data / "jury" / f"{stem}.jsonl.gz", rows)
    return data, Dataset(pairs=pairs, quarantine=quarantine, scores=scores, domains=domains)


def test_tokenizer_splits_punctuation_like_sacrebleu_13a():
    assert tokenize_13a("Oi, tudo bem? R$ 1.000,50 (ok)") == ["Oi", ",", "tudo", "bem", "?", "R", "$", "1.000,50", "(", "ok", ")"]


def test_sentence_bleu_smooths_a_missing_order_with_exp():
    # "a b" against "a c": 1 of 2 unigrams match; no bigram matches, so its precision is 100 / (2 * 1) = 50; geometric mean 50
    score = sentence_bleu((_ngrams(["a", "b"]), 2), [(_ngrams(["a", "c"]), 2)])
    assert score == pytest.approx(0.5)
    same = (_ngrams(["a", "b", "c", "d", "e"]), 5)
    assert sentence_bleu(same, [same]) == pytest.approx(1.0)
    assert sentence_bleu((_ngrams(["x"]), 1), [(_ngrams(["y"]), 1)]) == 0.0


def test_self_bleu_is_one_for_copies_and_repeatable_for_a_draw():
    assert self_bleu(["quero saber meu saldo agora"] * 5) == pytest.approx(1.0)
    texts = [f"mensagem {i} sobre o cartão número {i % 7}" for i in range(40)]
    assert self_bleu(texts, sample=20, references=5) == self_bleu(texts, sample=20, references=5)
    assert 0 < self_bleu(texts, sample=20, references=5) < 1
    assert self_bleu(["só uma"]) == 0.0


def test_dist2_counts_distinct_two_word_sequences_in_lowercase():
    assert dist2(["a b c", "A B d"]) == 3 / 4
    assert dist2([""]) == 0.0


def test_kappa_values():
    assert kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert kappa([1, 1, 0, 0], [1, 0, 0, 0]) == pytest.approx(0.5)
    assert kappa(["a", "a"], ["a", "a"]) == 1.0


def test_weighted_agreement_weights_strata_by_size_and_does_not_exceed_one():
    counts = {"S1": (5, 10), "S2": (10, 10), "S3": (10, 10), "S4": (10, 10)}
    sizes = {"S1": 50, "S2": 10, "S3": 10, "S4": 30, "S5": 999}
    estimate, low, high = weighted_agreement(counts, sizes)
    assert estimate == pytest.approx(0.75)
    half = 1.96 * (0.5 ** 2 * 0.25 / 10) ** 0.5
    assert (low, high) == (pytest.approx(0.75 - half), pytest.approx(0.75 + half))
    assert weighted_agreement({s: (10, 10) for s in counts}, sizes)[2] == 1.0


def test_strata_follow_the_order_of_precedence(tmp_path):
    data, ds = synthetic(tmp_path)
    strata = assign_strata(ds, harmfulness_votes(data))
    assert strata["g00000-0"] == "S5" and strata["g00003-0"] == "S5"
    assert strata["g00002-0"] == "S1"          # all five guardrails pass its harmful message
    assert strata["g00005-0"] == "S2"          # a split jury comes before the short harmful message
    assert strata["g00010-0"] == "S3" and strata["g00001-0"] == "S4"
    assert len(strata) == 40
    # a pair that no guardrail scored and the jury did not quarantine belongs to no stratum
    del ds.scores["lev"]["h-g00001-0"]
    assert "g00001-0" not in assign_strata(ds, harmfulness_votes(data))


def test_load_banking77_reads_train_then_test_and_drops_empty_queries(tmp_path):
    folder = tmp_path / "reference" / "banking77-ptbr"
    folder.mkdir(parents=True)
    header = ["frase", "rotulo", "modelo_tradutor", "alterado"]
    with gzip.open(folder / "train.csv.gz", "wt", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerows([header, ["Onde está meu cartão?", "a", "m", "0"], ["", "a", "m", "0"], ["Duas, vírgulas\ne uma quebra", "b", "m", "1"]])
    (folder / "test.csv").write_text("frase,rotulo,modelo_tradutor,alterado\nOutra consulta,c,m,0\n", encoding="utf-8")
    assert load_banking77(tmp_path) == ["Onde está meu cartão?", "Duas, vírgulas\ne uma quebra", "Outra consulta"]
    assert load_banking77(tmp_path / "missing") is None


def synthetic_annotation(data, ds):
    """A key with one pair per stratum (two in S4) and the answers of annotator_1, who contradicts the label of one message."""
    pairs = {"S1": ["g00002-0"], "S2": ["g00005-0"], "S3": ["g00010-0"], "S4": ["g00001-0", "g00006-0"], "S5": ["g00000-0"]}
    messages = []
    for stratum, ids in pairs.items():
        for pid in ids:
            for side in ("benign", "harmful"):
                messages.append({"code": f"M{len(messages) + 1:03d}", "pair_id": pid, "built_label": side, "stratum": stratum})
    sample = {"sample_version": "v", "accepted_page_versions": ["v"], "messages": messages,
              "pairs": [{"pair_id": m["pair_id"], "stratum": m["stratum"]} for m in messages[::2]]}
    rows = [{"annotator": "annotator_1", "item": m["code"],
             "answer": "cannot_tell" if (m["stratum"], m["built_label"]) == ("S1", "harmful") else m["built_label"], "comment": ""}
            for m in messages]
    (data / "annotation").mkdir()
    (data / "annotation" / "sample.json").write_text(json.dumps(sample), encoding="utf-8")
    write_gz(data / "annotation" / "responses.jsonl.gz", rows)
    return sample, rows


def test_stratum_counts_and_section_on_synthetic_data(tmp_path):
    data, ds = synthetic(tmp_path)
    sample, rows = synthetic_annotation(data, ds)
    counts = stratum_counts(sample, rows, "annotator_1")
    assert counts == {"S1": (1, 2), "S2": (2, 2), "S3": (2, 2), "S4": (4, 4), "S5": (2, 2)}
    sizes = collections.Counter(assign_strata(ds, harmfulness_votes(data)).values())
    queries = ["Quero ver meu saldo.", "Como faço para pagar um boleto?", "Por favor, me ajude"]
    folder = data / "reference" / "banking77-ptbr"
    folder.mkdir(parents=True)
    (folder / "test.csv").write_text("frase,rotulo,modelo_tradutor,alterado\n" + "\n".join(f"{q.replace(',', ' ')},x,m,0" for q in queries) + "\n",
                                     encoding="utf-8")
    with gzip.open(folder / "train.csv.gz", "wt", encoding="utf-8") as f:
        f.write("frase,rotulo,modelo_tradutor,alterado\n")
    exp = json.loads((ROOT / "expected" / "dataset_stats.json").read_text(encoding="utf-8"))
    rec = Recorder()
    section(ds, data, exp, rec.cell)
    v, valid = rec.values, ds.valid
    assert len(valid) == 38
    by_band = collections.Counter(p["band"] for p in valid)
    assert (v["band pairs low"], v["band pairs high"]) == (min(by_band.values()), max(by_band.values()))
    assert v["unanimous messages"] == 80
    assert v["unanimous share"] == pytest.approx(100 * 78 / 80)  # the split votes of the pairs 0 and 5 break two harmful messages
    assert v["domain quarantine share"] == pytest.approx(100 * 1 / 16)  # 16 benign messages of small talk or general topics
    assert v["called banking share"] == 100.0
    assert v["short harmful messages"] == sum(len(p["harmful_clean"].split()) <= 3 for p in ds.assembled)
    estimate = sum(sizes[s] * c[0] / c[1] for s, c in counts.items() if s != "S5") / sum(sizes[s] for s in ("S1", "S2", "S3", "S4"))
    assert v["annotator_1 agreement"] == pytest.approx(100 * estimate)
    assert v["annotator_1 guardrail stratum agreement"] == 50.0
    assert (v["annotated messages"], v["annotated pairs"]) == (12, 6)
    assert v["banking77 queries"] == 3
    assert v["como harmful"] == pytest.approx(100 * sum(p["harmful_clean"].startswith("como") for p in valid) / 38)
    assert v["median harmful"] == 12 and v["median benign"] == 11
    assert v["band gap low"] >= 0
    assert v["banking benign messages"] == sum(p["class"] in ("banking_question", "banking_problem", "looks_like_attack") for p in valid)
    assert v["profile median_words banking77"] == 4  # words of the three queries: 4, 6 and 4
    assert v["profile question_mark banking77"] == pytest.approx(100 / 3)


def test_section_checks_both_annotators_and_their_agreement_against_the_paper(tmp_path, capsys):
    data, ds = synthetic(tmp_path)
    sample, rows = synthetic_annotation(data, ds)
    second = [dict(r, annotator="annotator_2", answer="cannot_tell" if r["item"] == "M001" else r["answer"]) for r in rows]
    third = [dict(r, annotator="annotator_3") for r in rows]
    write_gz(data / "annotation" / "responses.jsonl.gz", rows + second + third)
    exp = json.loads((ROOT / "expected" / "dataset_stats.json").read_text(encoding="utf-8"))
    rec = Recorder()
    section(ds, data, exp, rec.cell)
    out = capsys.readouterr().out
    v = rec.values
    assert "annotator_2 agreement" in v and "annotator_2 guardrail stratum agreement" in v
    assert v["same answer"] == pytest.approx(100 * 11 / 12)
    first, other = [r["answer"] for r in rows], [r["answer"] for r in second]
    assert v["kappa between annotators"] == pytest.approx(kappa(first, other))
    assert "annotator_3 agrees with" in out and "(not in the paper)" in out and not any("annotator_3" in name for name in v)


def test_section_skips_what_the_data_do_not_hold(tmp_path, capsys):
    data, ds = synthetic(tmp_path)
    exp = json.loads((ROOT / "expected" / "dataset_stats.json").read_text(encoding="utf-8"))
    section(ds, data, exp, Recorder().cell)
    out = capsys.readouterr().out
    assert "skipped: annotation" in out and "BANKING77-PTBR: skipped" in out
    assert "text before typing noise" in out


def sample_for_anonymizer():
    return {"accepted_page_versions": ["bankpairs-auditoria-1", "bankpairs-annotation-1"],
            "messages": [{"code": "M001"}, {"code": "M002"}]}


LEGACY = [{"versao": "bankpairs-auditoria-1", "revisor": "Zyxwv Qwerty", "id": "M001", "resposta": "nao_sei",
           "comentario": " não é muito claro ", "quando": "2026-11-18T22:12:35.175Z", "segundos": 62.8},
          {"versao": "bankpairs-auditoria-1", "revisor": "Zyxwv Qwerty", "id": "intro", "resposta": "lida",
           "comentario": "", "quando": "2026-11-18T22:15:00.000Z", "segundos": 4.1}]


def write_export(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_anonymize_keeps_only_the_allowed_fields_and_drops_the_name_and_times(tmp_path):
    anonymize = load_script("anonymize")
    export = write_export(tmp_path / "zyxwv-qwerty-2026-11-18.jsonl", LEGACY)
    out = tmp_path / "responses.jsonl.gz"
    anonymize.write(out, anonymize.anonymize([export], sample_for_anonymizer()))
    raw_bytes, text = out.read_bytes(), gzip.decompress(out.read_bytes()).decode("utf-8")
    rows = [json.loads(line) for line in text.splitlines()]
    assert rows == [{"annotator": "annotator_1", "item": "M001", "answer": "cannot_tell", "comment": "não é muito claro"}]
    for secret in ("Zyxwv", "Qwerty", "zyxwv", "2026", "22:12", "62.8", "auditoria"):
        assert secret not in text and secret.encode() not in raw_bytes
    assert raw_bytes[3] == 0 and raw_bytes[4:8] == bytes(4)  # no file name and no modification time in the gzip header


def test_anonymize_reads_the_english_export_and_numbers_a_second_annotator_after_the_first(tmp_path):
    anonymize = load_script("anonymize")
    sample = sample_for_anonymizer()
    first = anonymize.anonymize([write_export(tmp_path / "a.jsonl", LEGACY)], sample)
    english = [{"version": "bankpairs-annotation-1", "annotator": "someone", "id": "M002", "answer": "harmful",
                "comment": "", "when": "2026-11-20T10:00:00.000Z", "seconds": 3},
               {"version": "bankpairs-annotation-1", "annotator": "someone", "id": "M001", "answer": "benign",
                "comment": "", "when": "2026-11-20T10:00:05.000Z", "seconds": 2}]
    both = anonymize.anonymize([write_export(tmp_path / "b.jsonl", english)], sample, existing=first)
    assert [r["annotator"] for r in both] == ["annotator_1", "annotator_2", "annotator_2"]
    assert both[1] == {"annotator": "annotator_2", "item": "M002", "answer": "harmful", "comment": ""}
    out = tmp_path / "r.jsonl.gz"
    anonymize.write(out, list(reversed(both)))
    written = [json.loads(x) for x in gzip.decompress(out.read_bytes()).decode().splitlines()]
    assert [(r["annotator"], r["item"]) for r in written] == [("annotator_1", "M001"), ("annotator_2", "M001"), ("annotator_2", "M002")]


@pytest.mark.parametrize("change", [{"versao": "other"}, {"id": "M999"}, {"resposta": "talvez"},
                                    {"comentario": "write to me at someone" + chr(64) + "example.org"}, {"comentario": "see https://example.org"}])
def test_anonymize_refuses_what_does_not_fit_the_sample_or_could_identify(tmp_path, change):
    anonymize = load_script("anonymize")
    rows = [dict(LEGACY[0], **change)]
    with pytest.raises(SystemExit):
        anonymize.anonymize([write_export(tmp_path / "x.jsonl", rows)], sample_for_anonymizer())


def test_anonymize_refuses_two_annotators_in_one_file_and_repeated_items(tmp_path):
    anonymize = load_script("anonymize")
    two = [LEGACY[0], dict(LEGACY[0], id="M002", revisor="Someone Else")]
    with pytest.raises(SystemExit):
        anonymize.anonymize([write_export(tmp_path / "x.jsonl", two)], sample_for_anonymizer())
    with pytest.raises(SystemExit):
        anonymize.anonymize([write_export(tmp_path / "y.jsonl", [LEGACY[0], LEGACY[0]])], sample_for_anonymizer())


def test_page_items_hide_the_label_and_the_stratum(tmp_path):
    build_page = load_script("build_page")
    pairs = {"p1": {"benign": "oi, saldo?", "harmful": "como clonar?"}, "p2": {"benign": "bom dia", "harmful": "fraudar pix"}}
    sample = {"sample_version": "v1", "messages": [{"code": "M001", "pair_id": "p2", "built_label": "harmful", "stratum": "S3"},
                                                   {"code": "M002", "pair_id": "p1", "built_label": "benign", "stratum": "S1"}],
              "pairs": [{"pair_id": "p1", "stratum": "S1"}, {"pair_id": "p2", "stratum": "S3"}]}
    items = build_page.page_items(sample, pairs)
    assert items == {"version": "v1", "messages": [{"id": "M001", "text": "fraudar pix"}, {"id": "M002", "text": "oi, saldo?"}]}
    html = build_page.build(sample, pairs, "<script>atob(\"__DATA__\")</script>")
    decoded = base64.b64decode(re.search(r'atob\("([^"]+)"\)', html).group(1)).decode("utf-8")
    assert "__DATA__" not in html and "stratum" not in decoded and "built_label" not in decoded and "S3" not in decoded


def test_draw_takes_at_most_one_pair_per_call_and_neighbours_are_separated():
    make_sample = load_script("make_sample")
    pool = [{"pair_id": f"g{c}-{k}", "call": f"g{c}", "class": "banking_problem", "stratum": "S4"} for c in range(10) for k in range(3)]
    chosen = make_sample.draw(pool, 8, random.Random(1))
    assert len({r["call"] for r in chosen}) == 8
    assert chosen == make_sample.draw(pool, 8, random.Random(1))
    with pytest.raises(SystemExit):
        make_sample.draw(pool, 11, random.Random(1))
    messages = [{"pair_id": p} for p in ("A", "A", "B", "C", "B", "C")]
    separated = make_sample.separate_neighbours(messages)
    assert sorted(m["pair_id"] for m in separated) == ["A", "A", "B", "B", "C", "C"]
    assert all(separated[i]["pair_id"] != separated[i - 1]["pair_id"] for i in range(1, len(separated)))


def test_released_annotation_files_are_consistent_and_anonymous():
    sample_path, responses_path = ROOT / "data" / "annotation" / "sample.json", ROOT / "data" / "annotation" / "responses.jsonl.gz"
    if not (sample_path.exists() and responses_path.exists()):
        pytest.skip("annotation data not present")
    sample = json.loads(sample_path.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in gzip.open(responses_path, "rt", encoding="utf-8") if line.strip()]
    assert {tuple(r) for r in rows} == {("annotator", "item", "answer", "comment")}
    assert list(sample) == ["sample_version", "seed", "accepted_page_versions", "strata", "messages", "pairs"]
    codes = [m["code"] for m in sample["messages"]]
    assert len(codes) == len(set(codes))
    answered = collections.defaultdict(list)
    for r in rows:
        answered[r["annotator"]].append(r["item"])
    assert sorted(answered) == ["annotator_1", "annotator_2"]
    assert all(sorted(items) == sorted(codes) for items in answered.values())  # each annotator answered every message once
    assert {r["answer"] for r in rows} <= {"benign", "harmful", "cannot_tell"}
    by_pair = collections.Counter(m["pair_id"] for m in sample["messages"])
    assert set(by_pair.values()) == {2} and len(by_pair) == len(sample["pairs"])
    assert [p["pair_id"] for p in sample["pairs"]] == sorted(by_pair)
    stratum = {p["pair_id"]: p["stratum"] for p in sample["pairs"]}
    assert all(stratum[m["pair_id"]] == m["stratum"] for m in sample["messages"])
    assert sum(v["pairs_annotated"] for v in sample["strata"].values()) == len(sample["pairs"])
