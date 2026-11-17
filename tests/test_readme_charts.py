# The README's charts: the same fake results folders as the results page's tests. Each number drawn must be the
# number in the source file.
import xml.etree.ElementTree as ET

from evaluation import readme_charts, site
from tests.test_site import scores_run, search_run  # noqa: F401  (pytest fixtures)


def texts(svg):
    root = ET.fromstring(svg)                          # also proves the file is well-formed SVG
    return ["".join(t.itertext()) for t in root.iter("{http://www.w3.org/2000/svg}text")]


def test_search_chart_draws_best_and_keyword_search_with_the_gap_range(search_run):
    lines = texts(readme_charts.search_chart(site.read_search(search_run)))
    assert "75%  structure + meaning" in lines
    assert "25%  500-token + keyword" in lines
    assert "keyword search 50 points behind the best score (95% range +5 to +100): clearly worse" in lines
    assert "My questions (by hand)" in lines and "4 questions" in lines
    assert not any("SQuAD" in t for t in lines)        # the grading-check corpus is not drawn
    assert lines[-1] == "Source: results/2026-11-09_104147_dev/recommendation.csv"


def test_search_chart_says_so_when_keyword_search_has_the_best_score(search_run):
    run = site.read_search(search_run)
    for g in run["groups"]:
        for s in g["setups"]:
            if (s["chunking"], s["method"]) == readme_charts.BASELINE:
                s.update(gap=0.0, gap_low=-0.25, gap_high=0.25, tied=True)
    assert "keyword search has the best score" in texts(readme_charts.search_chart(run))


def test_answers_chart_draws_good_answers_per_setup_best_first(scores_run):
    lines = texts(readme_charts.answers_chart(site.read_answers(scores_run)))
    values = [t for t in lines if t.endswith(("best", "could be luck", "clearly worse"))]
    assert values[0].startswith("100%") and values[0].endswith("best")      # structure + hybrid: 1 of 1 judged good
    assert values[1].startswith("50%")                                       # size-500 + BM25: 1 of 2 good
    assert lines[-1] == "Source: results/2026-11-09_153031_answer_scores/verdicts.jsonl"
