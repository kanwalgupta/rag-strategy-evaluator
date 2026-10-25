# Tests for the table arithmetic in the run command: three made-up questions, numbers checked by hand.
import math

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
    assert s["pieces10"] == pytest.approx(2 / 3)                         # one-piece rows: 1, 1, 0


def test_summary_pieces_gives_partial_credit_to_an_all_row():
    two = {"id": "fa-x", "gold_mode": "all", "gold": [{**GOLD, "piece": 1}, {"doc": "N.txt", "start": 9000, "end": 9020, "piece": 2}]}
    g = grade(two, [HIT] + [JUNK] * 9)                                   # piece 1 in HIT, piece 2 nowhere
    assert g["top10"] is False and g["pieces10"] == 0.5


def test_run_stops_with_a_message_when_there_is_nothing_to_score(monkeypatch):
    # e.g. a new corpus whose questions have no dev split yet: stop before chunking, with a clear message
    import sys
    import evaluation.run as run
    monkeypatch.setattr(run, "load_questions", lambda split, corpus="squad": [])
    monkeypatch.setattr(sys, "argv", ["run"])
    with pytest.raises(SystemExit) as stop:
        run.main()
    assert "nothing to score" in str(stop.value)


def test_grade_reports_touched_and_the_budget_when_given_a_token_counter():
    class OneTokenPerCharacter:
        count = staticmethod(len)
        keep_end = staticmethod(lambda text, n: min(n, len(text)))
    hit, junk = {**HIT, "text": "x" * 2000}, {**JUNK, "text": "y" * 2000}
    g = grade(ROW, [hit] + [junk] * 9, OneTokenPerCharacter())
    assert g["touched10"] is True
    assert g["budget"] is True                                           # 2,000 characters of HIT hold the answer


def test_sign_test_by_hand():
    from evaluation.run import sign_test
    assert sign_test(0, 0) == 1.0
    assert sign_test(5, 1) == pytest.approx(14 / 64)                     # 2 x (1 + 6) / 2^6 = 0.219
    assert sign_test(12, 3) == pytest.approx(2 * sum(math.comb(15, i) for i in range(4)) / 2 ** 15)


def test_tag_slices_put_a_question_with_two_tags_in_both():
    from evaluation.run import in_slice, make_slices
    rows = [{"id": "fa-1", "group": "FastAPI", "kind": "list", "where": "code", "tags": "exclusion;paraphrase"},
            {"id": "fa-2", "group": "FastAPI", "kind": "list", "where": "code", "tags": "paraphrase"},
            {"id": "fa-3", "group": "FastAPI", "kind": "list", "where": "code", "tags": ""}]
    slices = make_slices(rows)
    assert ("tag", "exclusion") in slices and ("tag", "paraphrase") in slices
    assert ("kind", "list") not in slices                                # one value only: no extra table
    assert [r["id"] for r in rows if in_slice(r, "tag", "paraphrase")] == ["fa-1", "fa-2"]
    assert [r["id"] for r in rows if in_slice(r, "tag", "exclusion")] == ["fa-1"]
    assert not in_slice(rows[2], "tag", "")                              # untagged rows are in no tag slice


def test_unanswerable_counted_per_group_and_tag():
    from evaluation.run import unanswerable_counts
    qs = [{"id": "fa-1", "source": "llm-written", "gold": [], "tags": ["false-premise"]},
          {"id": "fa-2", "source": "hand-written", "gold": [], "tags": None},
          {"id": "hw-1", "source": "hand-written", "gold": [], "tags": []},
          {"id": "fa-3", "source": "llm-written", "gold": [GOLD], "tags": ["false-premise"]}]
    assert unanswerable_counts(qs) == {"FastAPI llm-written": 1, "FastAPI hand-written": 1, "hand-written": 1,
                                       "tag false-premise": 1}


def test_fastapi_questions_are_grouped_by_who_wrote_them():
    from evaluation.run import group_of
    assert group_of({"id": "fa-001", "source": "hand-written"}) == "FastAPI hand-written"
    assert group_of({"id": "fa-041", "source": "llm-written"}) == "FastAPI llm-written"
    assert group_of({"id": "hw-001", "source": "hand-written"}) == "hand-written"      # SQuAD files keep one group each
    from evaluation.run import make_slices
    rows = [{"id": "fa-1", "group": "FastAPI hand-written", "kind": "", "where": "", "tags": ""},
            {"id": "fa-2", "group": "FastAPI llm-written", "kind": "", "where": "", "tags": ""}]
    assert make_slices(rows) == [("group", "FastAPI hand-written"), ("group", "FastAPI llm-written")]
