"""The README's cell counts must be those of the run: the reproduction fails when they drift."""
from pathlib import Path

from bankpairs.reproduce import readme_count_differences

README = ('<img src="docs/assets/badge-reproduction.svg" alt="reproduction: 359/359 cells">\n'
          "359 cells match the paper, 0 differ (19.5 s, recomputed on this machine from data/).\n"
          "without it the run skips those 13 cells, says so, and checks the other 346.\n")


def test_counts_that_match_the_run_pass():
    assert readme_count_differences(README, 359, 0) == []
    assert readme_count_differences(README, 359, 13) == []


def test_a_new_cell_without_a_readme_update_is_caught():
    found = readme_count_differences(README, 360, 0)
    assert len(found) == 3  # the badge, the sample output and the numpy sentence


def test_a_wrong_number_of_skipped_cells_is_caught():
    assert readme_count_differences(README, 359, 12) == ["README says 13 cells are skipped without numpy, this run skipped 12"]


def test_the_repository_readme_states_one_total():
    text = (Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8")
    totals = {n for n in range(300, 500) if not readme_count_differences(text, n, 0)}
    assert len(totals) == 1, "the README gives cell counts that do not agree with each other"
