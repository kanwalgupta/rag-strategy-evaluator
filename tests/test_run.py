# Tests for the table arithmetic in the run command: three made-up questions, numbers checked by hand.
import pytest

from evaluation.run import grade, summarize

GOLD = {"doc": "N.txt", "start": 147, "end": 165}
ROW = {"id": "sq-x", "gold": [GOLD]}
HIT = {"doc": "N.txt", "start": 0, "end": 2000}
JUNK = {"doc": "N.txt", "start": 5000, "end": 7000}


def test_grade_one_question_found_at_rank_3():
    g = grade(ROW, [JUNK, JUNK, HIT] + [JUNK] * 7)
    assert (g["top1"], g["top3"], g["top5"], g["top10"]) == (False, True, True, True)
    assert g["rr"] == pytest.approx(1 / 3)
    assert g["rank"] == 3
    assert g["fully10"] is True


def test_grade_not_in_top_10_has_no_rank():
    g = grade(ROW, [JUNK] * 10 + [HIT])
    assert g["rr"] == 0 and g["rank"] is None and g["top10"] is False


def test_summary_averages_by_hand():
    # found at rank 1, rank 2, and not at all: top 1 = 1/3, top 3 = 2/3, MRR = (1 + 0.5 + 0) / 3 = 0.5
    results = [grade(ROW, [HIT] + [JUNK] * 9), grade(ROW, [JUNK, HIT] + [JUNK] * 8), grade(ROW, [JUNK] * 10)]
    s = summarize(results)
    assert s["n"] == 3
    assert s["top1"] == pytest.approx(1 / 3)
    assert s["top3"] == pytest.approx(2 / 3)
    assert s["mrr"] == pytest.approx(0.5)


def test_run_stops_with_a_message_when_there_is_nothing_to_score(monkeypatch):
    # e.g. a new corpus whose questions have no dev split yet: stop before chunking, with a clear message
    import sys
    import evaluation.run as run
    monkeypatch.setattr(run, "load_questions", lambda split: [])
    monkeypatch.setattr(sys, "argv", ["run"])
    with pytest.raises(SystemExit) as stop:
        run.main()
    assert "nothing to score" in str(stop.value)
