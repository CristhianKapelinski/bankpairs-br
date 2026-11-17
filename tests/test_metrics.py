from bankpairs.metrics import auc, best_threshold, budget_threshold, rates


def test_auc_perfect_and_chance():
    assert auc([0.9, 0.8], [0.1, 0.2]) == 1.0
    assert auc([0.5, 0.5], [0.5, 0.5]) == 0.5


def test_rates_count_blocked_at_or_above_threshold():
    r = rates(benign=[0.1, 0.6], harmful=[0.9, 0.4], threshold=0.5)
    assert r.benign_blocked == 50.0
    assert r.harmful_passed == 50.0
    assert r.pairs_correct == 50.0


def test_best_threshold_tie_goes_to_closest_to_half():
    # every threshold in (0.2, 0.8] separates the two sides perfectly; the one closest to 0.5 wins
    assert best_threshold(benign=[0.2, 0.2], harmful=[0.8, 0.8]) == 0.5


def test_budget_threshold_lowest_within_budget():
    benign = [k / 100 for k in range(100)]
    assert budget_threshold(benign, 1.0) == 0.985
