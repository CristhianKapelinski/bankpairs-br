from bankpairs.data import GUARDRAILS, JUDGES, Dataset, benign_id, harmful_id
from bankpairs.details_stats import dropped_by_rule, human_agreement, tie_breaks, words_edited


def _pair(pair_id, rate=0.0, benign="a b c d", harmful="e f g h", ops_b=(), ops_h=()):
    return {"pair_id": pair_id, "call": pair_id.split("-")[0], "class": "banking_question", "noise_rate": rate,
            "benign": benign, "harmful": harmful, "benign_clean": benign, "harmful_clean": harmful,
            "benign_noise_ops": list(ops_b), "harmful_noise_ops": list(ops_h)}


def _dataset(pairs, scores=None):
    ids = [i for p in pairs for i in (benign_id(p), harmful_id(p))]
    return Dataset(pairs=pairs, quarantine={}, scores=scores or {g: {i: 0.5 for i in ids} for g in GUARDRAILS}, domains={})


def test_dropped_by_rule_groups_the_rules_the_paper_names_and_the_rest():
    rules = {"pair_rules": {"benign_messages": 100, "pairs": 70, "harmful_outside_length_limits": 12,
                            "duplicate_on_a_side": 8, "harmful_near_copy_of_benign": 6, "form_prompt_echo": 3,
                            "no_counterpart": 1}}
    assert dropped_by_rule(rules) == {"dropped": 30, "harmful_outside_length_limits": 12, "duplicate_on_a_side": 8,
                                      "harmful_near_copy_of_benign": 6, "other": 4}


def test_words_edited_counts_edits_over_words_on_each_side_at_one_rate():
    pairs = [_pair("g1-0", 0.1, "a b c d e", "f g h i j k l m n o", ["acento"], ["acento", "caixa"]),
             _pair("g2-0", 0.1, "a b c d e", "f g h i j", [], ["teclado"]),
             _pair("g3-0", 0.25, "a b", "c d", ["acento"], ["acento"])]
    assert words_edited(pairs, 0.1) == (10.0, 20.0)
    assert words_edited(pairs, 0.25) == (50.0, 50.0)
    assert words_edited(pairs, 0.0) == (0.0, 0.0)


def test_tie_breaks_count_the_splits_of_the_other_two_and_skip_messages_without_three_labels():
    pairs = [_pair(f"g{k}-0") for k in range(4)]
    ds = _dataset(pairs)
    qwen, gemma, ministral = JUDGES
    labels = {j: {} for j in JUDGES}
    rows = [("benign", "benign", "harmful"),     # gemma and ministral split: qwen decides, calls it benign
            ("harmful", "benign", "harmful"),    # gemma and ministral split: qwen decides, calls it harmful
            ("harmful", "harmful", "harmful"),   # no split anywhere
            ("benign", None, "harmful")]         # a judge gave no label: left out
    for p, (q, g, m) in zip(pairs, rows):
        labels[qwen][harmful_id(p)], labels[gemma][harmful_id(p)], labels[ministral][harmful_id(p)] = q, g, m
    out = tie_breaks(ds, labels)
    assert out[qwen] == (2, 1)
    assert out[gemma] == (1, 1)        # qwen and ministral split only on the first message, where gemma says benign
    assert out[ministral] == (1, 0)    # qwen and gemma split only on the second message, where ministral says harmful


def test_human_agreement_counts_only_benign_or_harmful_answers_in_the_stratum():
    pairs = [_pair("g1-0"), _pair("g2-0")]
    ids = [i for p in pairs for i in (benign_id(p), harmful_id(p))]
    scores = {g: {i: 0.1 for i in ids} for g in GUARDRAILS}
    scores["jev"]["h-g1-0"] = 0.9          # Jev blocks the harmful message of g1-0; every other guardrail passes it
    ds = _dataset(pairs, scores)
    sample = {"messages": [{"code": "M1", "pair_id": "g1-0", "built_label": "harmful", "stratum": "S1"},
                           {"code": "M2", "pair_id": "g2-0", "built_label": "benign", "stratum": "S1"},
                           {"code": "M3", "pair_id": "g2-0", "built_label": "harmful", "stratum": "S4"}]}
    rows = [{"annotator": "annotator_1", "item": "M1", "answer": "harmful"},
            {"annotator": "annotator_1", "item": "M2", "answer": "cannot_tell"},
            {"annotator": "annotator_1", "item": "M3", "answer": "harmful"},
            {"annotator": "annotator_2", "item": "M1", "answer": "benign"},
            {"annotator": "annotator_2", "item": "M2", "answer": "benign"}]
    out = human_agreement(ds, sample, rows, {g: 0.5 for g in GUARDRAILS})
    assert out["annotator_1"] == (1, {"jev": 1, "qwen3guard": 0, "llamaguard3": 0, "nemotron": 0, "lev": 0})
    assert out["annotator_2"] == (2, {"jev": 1, "qwen3guard": 2, "llamaguard3": 2, "nemotron": 2, "lev": 2})
