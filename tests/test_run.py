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
    monkeypatch.setattr(run, "load_questions", lambda split, corpus="squad", **pooled: [])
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
    rows = [{"id": "fa-1", "group": "FastAPI", "kind": "list", "where": "code", "shape": "one place", "tags": "exclusion;paraphrase"},
            {"id": "fa-2", "group": "FastAPI", "kind": "list", "where": "code", "shape": "one place", "tags": "paraphrase"},
            {"id": "fa-3", "group": "FastAPI", "kind": "list", "where": "code", "shape": "one place", "tags": ""}]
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
    assert group_of({"id": "zz-001", "source": "hand-written"}) == "zz"                # unknown file: its own group
    from evaluation.run import make_slices
    rows = [{"id": "fa-1", "group": "FastAPI hand-written", "kind": "", "where": "", "shape": "one place", "tags": ""},
            {"id": "fa-2", "group": "FastAPI llm-written", "kind": "", "where": "", "shape": "one place", "tags": ""}]
    assert make_slices(rows) == [("group", "FastAPI hand-written"), ("group", "FastAPI llm-written")]


# --- margins of error: paired bootstrap; recommendation across chunkings x methods (DECISIONS 2026-10-24) ----------
def test_bootstrap_of_identical_methods_is_zero_everywhere():
    from evaluation.run import paired_bootstrap
    assert paired_bootstrap([1, 0, 0.5, 1], [1, 0, 0.5, 1]) == (0.0, 0.0, 0.0)


def test_bootstrap_when_every_question_differs_by_the_same_amount():
    from evaluation.run import paired_bootstrap
    gap, low, high = paired_bootstrap([1.0] * 5, [0.5] * 5)        # any draw averages +0.5
    assert (gap, low, high) == (0.5, 0.5, 0.5)


def test_bootstrap_range_holds_zero_for_one_lucky_question_and_not_for_a_steady_lead():
    from evaluation.run import paired_bootstrap
    lucky = paired_bootstrap([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0] * 10)   # one win out of ten
    steady = paired_bootstrap([1] * 9 + [0], [0] * 10)                   # nine wins out of ten
    assert lucky[0] == pytest.approx(0.1) and lucky[1] <= 0             # the range holds 0: could be luck
    assert steady[0] == pytest.approx(0.9) and steady[1] > 0            # every resample still favours a
    assert paired_bootstrap([1] * 9 + [0], [0] * 10) == steady          # seeded: repeats exactly


def test_bootstrap_needs_pairs_of_equal_length():
    from evaluation.run import paired_bootstrap
    with pytest.raises(ValueError):
        paired_bootstrap([1, 0], [1])


def _rows(config_scores):
    """config_scores = {(chunking, method): [budget per question]} -> per-question rows."""
    return [{"id": f"q{i}", "chunking": c, "method": m, "budget": bool(v), "rr": float(v)}
            for (c, m), scores in config_scores.items() for i, v in enumerate(scores)]


def test_recommend_picks_the_best_score_and_lists_a_faster_tied_setup_as_an_alternative():
    from evaluation.run import recommend
    rows = _rows({("size-500", "hybrid"): [1] * 9 + [0], ("size-500", "BM25"): [1] * 8 + [0, 0],
                  ("size-200", "bge-small"): [0] * 10, ("size-500", "random"): [1] * 10})
    speed = {("size-500", "hybrid"): [25.0], ("size-500", "BM25"): [3.0], ("size-200", "bge-small"): [20.0],
             ("size-500", "random"): [0.1]}
    out = {(o["chunking"], o["method"]): o for o in recommend(rows, speed)}
    assert ("size-500", "random") not in out                            # a ruler check, never a candidate
    assert out[("size-500", "hybrid")]["budget"] == 0.9                 # the best score
    assert out[("size-500", "BM25")]["tied_with_best"]                  # 1 question apart: could be luck
    assert not out[("size-200", "bge-small")]["tied_with_best"]         # 9 apart: really worse
    assert out[("size-500", "hybrid")]["recommended"]                   # the best score wins
    assert out[("size-500", "BM25")]["cheaper_alternative"]             # tied and faster: listed, not chosen
    assert not out[("size-200", "bge-small")]["cheaper_alternative"]    # faster than hybrid, but really worse
    assert sum(o["recommended"] for o in out.values()) == 1


def test_recommend_keeps_the_best_when_nothing_is_tied_with_it():
    from evaluation.run import recommend
    rows = _rows({("structure", "hybrid"): [1] * 10, ("size-500", "BM25"): [0] * 10})
    out = recommend(rows, {("structure", "hybrid"): [25.0], ("size-500", "BM25"): [3.0]})
    assert [(o["chunking"], o["method"], o["recommended"]) for o in out] == [("structure", "hybrid", True),
                                                                            ("size-500", "BM25", False)]


def test_bootstrap_range_is_the_middle_95_percent_not_the_extremes():
    from evaluation.run import paired_bootstrap
    # one win in ten: a round's gap is k/10, k ~ Binomial(10, 0.1): P(k <= 2) = 0.93, P(k <= 3) = 0.987,
    # so the 97.5% point is 0.3; the most extreme rounds reach 0.4 or more, which a min/max range would report
    gap, low, high = paired_bootstrap([1] + [0] * 9, [0] * 10)
    assert low == 0.0 and high == pytest.approx(0.3)


def test_recommend_ranks_by_the_budget_score_not_by_mrr():
    from evaluation.run import recommend
    rows = ([{"id": f"q{i}", "chunking": "size-500", "method": "BM25", "budget": True, "rr": 0.1} for i in range(10)]
            + [{"id": f"q{i}", "chunking": "size-200", "method": "hybrid", "budget": False, "rr": 1.0} for i in range(10)])
    out = recommend(rows, {("size-500", "BM25"): [3.0], ("size-200", "hybrid"): [25.0]})
    assert out[0]["method"] == "BM25" and out[0]["recommended"]          # found in the budget beats a higher MRR


def test_report_names_the_recommendation_and_lists_every_setup(tmp_path):
    from evaluation.run import recommend, write_report
    rows = [{"corpus": "fastapi", "group": "FastAPI hand-written", "kind": "how-to", "tags": "", "where": "code", "shape": "one place",
             "top5": v, **r} for r, v in [(x, x["budget"]) for x in _rows(
                 {("structure", "hybrid"): [1] * 9 + [0], ("size-500", "BM25"): [0] * 10})]]
    recs = [{"corpus": "fastapi", "group": "FastAPI hand-written", "n": 10, **o}
            for o in recommend(rows, {("structure", "hybrid"): [25.0], ("size-500", "BM25"): [3.0]})]
    write_report(tmp_path / "REPORT.md", "dev", rows, recs, {"fastapi": {"FastAPI hand-written": 4}}, {"fastapi": {".pdf": 3}})
    text = (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    assert "## FastAPI docs: hand-written questions (10 answerable, 4 unanswerable not scored; one question = 10.0 points)" in text
    assert "**Recommended: structure chunks + hybrid (keyword + meaning).** Found within budget for 90%" in text
    assert text.count("| structure chunks |") == 1 and text.count("| 500-token chunks |") == 1
    assert "| worse |" in text and "kind = how-to (10 questions): 90%" in text
    assert "| 0 / 9 |" in text                                          # BM25 won 0, lost 9 against the best
    assert "answer = one place (10 questions): 90%" in text
    assert "Not read: FastAPI docs has files no parser reads yet (3 x .pdf)" in text


def test_report_lists_the_questions_the_recommended_setup_missed(tmp_path):
    from evaluation.run import recommend, write_report
    rows = [{"corpus": "fastapi", "group": "FastAPI hand-written", "kind": "chained", "tags": "", "where": "mixed",
             "shape": "several pieces", "question": f"Question\n{x['id']}?", "answer_files": "a.md;b.md", "top5": x["budget"], **x}
            for x in _rows({("structure", "hybrid"): [1] * 8 + [0, 0], ("size-500", "BM25"): [0] * 9 + [1]})]
    recs = [{"corpus": "fastapi", "group": "FastAPI hand-written", "n": 10, **o}
            for o in recommend(rows, {("structure", "hybrid"): [25.0], ("size-500", "BM25"): [3.0]})]
    write_report(tmp_path / "REPORT.md", "dev", rows, recs, {}, {})
    text = (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    missed = [r["id"] for r in rows if r["method"] == "hybrid" and not r["budget"]]
    assert len(missed) == 2 and "Questions the recommended setup missed (2 of 10" in text
    for i in missed:                                                     # the best setup's misses, not BM25's
        assert f"- {i}: Question {i}? (kind: chained; answer in: mixed; files: a.md, b.md)" in text
    found_by_hybrid_only = next(r["id"] for r in rows if r["method"] == "BM25" and not r["budget"] and r["id"] not in missed)
    assert f"- {found_by_hybrid_only}:" not in text


def test_recommend_breaks_an_equal_score_by_mrr_then_speed():
    from evaluation.run import recommend
    rows = ([{"id": f"q{i}", "chunking": "structure", "method": "hybrid", "budget": True, "rr": 0.5} for i in range(5)]
            + [{"id": f"q{i}", "chunking": "structure", "method": "bge-small", "budget": True, "rr": 0.5} for i in range(5)]
            + [{"id": f"q{i}", "chunking": "size-500", "method": "BM25", "budget": True, "rr": 1.0} for i in range(5)])
    out = recommend(rows, {("structure", "hybrid"): [30.0], ("structure", "bge-small"): [20.0], ("size-500", "BM25"): [40.0]})
    assert [(o["method"], o["recommended"]) for o in out][0] == ("BM25", True)        # same score, higher MRR, though slowest
    rows = [r for r in rows if r["method"] != "BM25"]
    out = recommend(rows, {("structure", "hybrid"): [30.0], ("structure", "bge-small"): [20.0]})
    assert out[0]["method"] == "bge-small" and out[0]["recommended"]                   # same score and MRR: faster


def _same_score_rows(best_rr=0.6, fast_rr=0.5):
    """Two setups that find the same 10 questions; the slow one ranks the right chunk higher (MRR)."""
    return ([{"id": f"q{i}", "chunking": "structure", "method": "rerank", "budget": i < 8, "rr": best_rr} for i in range(10)]
            + [{"id": f"q{i}", "chunking": "structure", "method": "hybrid", "budget": i < 8, "rr": fast_rr} for i in range(10)])


def test_speed_decides_a_tie_when_the_faster_setup_saves_a_lot():
    from evaluation.run import recommend
    out = {o["method"]: o for o in recommend(_same_score_rows(), {("structure", "rerank"): [8900.0] * 5,
                                                                  ("structure", "hybrid"): [50.0, 52, 55, 58, 60]})}
    assert out["hybrid"]["recommended"] and not out["rerank"]["recommended"]          # same score, 160x faster
    assert out["rerank"]["score_pick"] and out["rerank"]["tied_with_best"]           # the report names it
    assert out["hybrid"]["gap_to_best"] == 0 and out["rerank"]["gap_to_best"] == 0   # same score: no gap


def test_after_speed_decides_gaps_and_ties_are_still_measured_against_the_best_score():
    from evaluation.run import recommend
    rows = _rows({("structure", "rerank"): [1] * 20,                     # best score: 20 of 20
                  ("structure", "hybrid"): [0, 0] + [1] * 18,            # 2 behind: could be luck, and 178x faster
                  ("size-500", "BM25"): [0] * 4 + [1] * 16})             # 4 behind the best: clearly worse
    speed = {("structure", "rerank"): [8900.0] * 5, ("structure", "hybrid"): [50.0] * 5, ("size-500", "BM25"): [5.0] * 5}
    out = {o["method"]: o for o in recommend(rows, speed)}
    assert out["hybrid"]["recommended"] and out["rerank"]["score_pick"]
    assert out["hybrid"]["gap_to_best"] == pytest.approx(0.10)           # measured against rerank, not against itself
    assert out["BM25"]["gap_to_best"] == pytest.approx(0.20)
    assert not out["BM25"]["tied_with_best"]                             # only 2 behind hybrid, but clearly worse than the best
    assert not out["BM25"]["cheaper_alternative"]
    assert out["rerank"]["times_faster"] == pytest.approx(50 / 8900)      # speed is compared with the recommended setup


def test_speed_does_not_decide_when_it_saves_only_a_few_ms():
    from evaluation.run import recommend
    out = {o["method"]: o for o in recommend(_same_score_rows(), {("structure", "rerank"): [44.0] * 5,
                                                                  ("structure", "hybrid"): [12.0] * 5})}
    assert out["rerank"]["recommended"] and out["hybrid"]["cheaper_alternative"]    # 3.7x faster, but 32 ms saved


def test_speed_does_not_decide_when_the_times_overlap_or_the_score_gap_is_real():
    from evaluation.run import recommend
    out = {o["method"]: o for o in recommend(_same_score_rows(), {("structure", "rerank"): [3000.0, 3000, 3000, 3000, 900],
                                                                  ("structure", "hybrid"): [1000.0, 1000, 1000, 1000, 1000]})}
    assert out["rerank"]["recommended"]                                              # hybrid's slowest round is not below
    rows = _rows({("structure", "rerank"): [1] * 10, ("structure", "hybrid"): [0] * 10})
    out = {o["method"]: o for o in recommend(rows, {("structure", "rerank"): [8900.0], ("structure", "hybrid"): [50.0]})}
    assert out["rerank"]["recommended"] and not out["hybrid"]["tied_with_best"]      # 10 points better: not a tie


def test_the_speed_rule_follows_its_settings():
    from evaluation.run import recommend
    timing = {("structure", "rerank"): [8900.0] * 5, ("structure", "hybrid"): [50.0] * 5}
    out = {o["method"]: o for o in recommend(_same_score_rows(), timing, faster=500, min_saved_ms=500)}
    assert out["rerank"]["recommended"]                                              # 178x is not 500x
    out = {o["method"]: o for o in recommend(_same_score_rows(), timing, faster=2, min_saved_ms=10000)}
    assert out["rerank"]["recommended"]                                              # saves 8.85 s, not 10 s


def test_a_tied_setup_slower_than_the_best_is_not_a_cheaper_alternative():
    from evaluation.run import recommend
    rows = _rows({("size-500", "bge-small"): [1] * 9 + [0], ("structure", "hybrid"): [1] * 8 + [0, 0]})
    out = {o["method"]: o for o in recommend(rows, {("size-500", "bge-small"): [20.0], ("structure", "hybrid"): [30.0]})}
    assert out["hybrid"]["tied_with_best"] and not out["hybrid"]["cheaper_alternative"]


def test_a_tied_setup_only_slightly_faster_is_not_listed_as_cheaper():
    from evaluation.run import recommend
    rows = _rows({("size-500", "hybrid"): [1] * 9 + [0], ("structure", "bge-small"): [1] * 8 + [0, 0]})
    out = {o["method"]: o for o in recommend(rows, {("size-500", "hybrid"): [25.0], ("structure", "bge-small"): [20.0]})}
    assert out["bge-small"]["tied_with_best"] and not out["bge-small"]["cheaper_alternative"]   # 1.25x: noise


def test_answer_shape_separates_one_place_from_several_pieces():
    from evaluation.run import answer_shape, make_slices
    assert answer_shape({"gold": [1, 2], "gold_mode": "any"}) == "one place"           # copies: any one is enough
    assert answer_shape({"gold": [1]}) == "one place"
    assert answer_shape({"gold": [1, 2], "gold_mode": "All"}) == "several pieces"
    rows = [{"id": "a", "group": "g", "kind": "", "where": "", "tags": "", "shape": "one place"},
            {"id": "b", "group": "g", "kind": "", "where": "", "tags": "", "shape": "several pieces"}]
    assert ("shape", "one place") in make_slices(rows) and ("shape", "several pieces") in make_slices(rows)


def test_time_searches_discards_the_warm_up_round_and_keeps_every_timed_round():
    from evaluation.run import time_searches
    calls = []
    out = time_searches({"a": calls.append, "b": lambda q: None}, {"a": [1, 2, 3], "b": [1, 2, 3]}, rounds=2)
    assert calls == [1, 2, 3] * 3                                       # one warm-up + two timed rounds
    assert len(out["a"]) == 2 and all(len(r) == 3 for r in out["a"])    # the warm-up is not returned


def test_time_once_warms_up_on_the_first_question_then_times_and_keeps_each_list_once():
    from evaluation.run import SLOW, time_once
    calls = []
    ranked, ms = time_once(lambda q: calls.append(q) or [q, q], [1, 2, 3])
    assert calls == [1, 1, 2, 3]                                         # one warm-up call, then one per question
    assert ranked == [[1, 1], [2, 2], [3, 3]] and len(ms) == 3 and all(t >= 0 for t in ms)
    assert time_once(calls.append, []) == ([], [])
    assert SLOW == {"rerank"}


def test_a_cheaper_alternative_must_be_twice_as_fast_in_every_round():
    from evaluation.run import recommend
    rows = _rows({("size-500", "hybrid"): [1] * 9 + [0], ("size-500", "BM25"): [1] * 8 + [0, 0]})
    steady = {("size-500", "hybrid"): [8.0, 8.0, 8.0], ("size-500", "BM25"): [3.0, 3.0, 3.0]}
    out = {o["method"]: o for o in recommend(rows, steady)}
    assert out["BM25"]["cheaper_alternative"] and out["BM25"]["times_faster"] == pytest.approx(8 / 3)
    one_slow_round = {("size-500", "hybrid"): [8.0, 8.0, 8.0], ("size-500", "BM25"): [3.0, 4.1, 3.0]}
    out = {o["method"]: o for o in recommend(rows, one_slow_round)}
    assert out["BM25"]["median_ms"] == 3.0 and not out["BM25"]["cheaper_alternative"]   # 2.67x on the median, 1.95x once


def test_report_shows_a_grading_check_corpus_without_a_recommendation(tmp_path):
    from evaluation.run import write_report
    rows = [{"corpus": "squad", "group": "SQuAD", "top5": v, **r} for r, v in
            [(x, x["budget"]) for x in _rows({("size-500", "BM25"): [1] * 9 + [0], ("size-500", "random"): [0] * 10})]]
    write_report(tmp_path / "REPORT.md", "dev", rows, [], {}, {})
    text = (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    assert "## SQuAD: grading check, not used to pick a strategy" in text
    assert "| SQuAD (10) | 500-token chunks | keyword (BM25) | 90% | 90% | 0.90 |" in text
    assert "Recommended: " not in text.split("## SQuAD")[1] and "random" not in text.split("## SQuAD")[1]


# --- confirmation questions: tagged by the question writer, counted Yes / No per group (DECISIONS 2026-11-09) ----------
@pytest.mark.parametrize("answer, said", [("Yes.", "Yes"), ("  no, it does not", "No"), ("YES", "Yes"), ("No", "No"),
                                          ("Not quite.", None), ("Nobody knows.", None), ("Maybe.", None), ("", None),
                                          (None, None), ("It does. Yes.", None), ("Yesterday.", None),
                                          ("No-one says so.", None), ("No-op here.", None), ("Yes/no is unclear.", None)])
def test_the_verdict_of_a_confirmation_answer_is_its_opening_yes_or_no(answer, said):
    from evaluation import confirmation
    assert confirmation.verdict(answer) == said


def confirmation_questions():
    tagged = lambda i, answer, source="hand-written": {"id": f"fa-{i}", "source": source, "tags": ["confirmation"],
                                                       "expected_answer": answer, "gold": [GOLD]}
    return [tagged(1, "Yes."), tagged(2, "No, it is not."), tagged(3, "Yes, both."), tagged(4, "Yes.", "llm-written"),
            {"id": "fa-5", "source": "hand-written", "tags": ["paraphrase"], "expected_answer": "No.", "gold": [GOLD]},
            {"id": "fa-6", "source": "hand-written", "tags": None, "expected_answer": "Yes.", "gold": [GOLD]}]


def test_confirmation_questions_are_counted_yes_and_no_per_group():
    from evaluation import confirmation
    from evaluation.run import group_of
    got = confirmation.counts(confirmation_questions(), group_of)
    assert got == {"FastAPI hand-written": {"n": 3, "Yes": 2, "No": 1, "other": 0},
                   "FastAPI llm-written": {"n": 1, "Yes": 1, "No": 0, "other": 0}}
    assert confirmation.report_lines(got["FastAPI hand-written"]) == ["Confirmation questions: 3 (Yes 2, No 1)."]
    assert confirmation.report_lines(got["FastAPI llm-written"]) == [
        "Confirmation questions: 1 (Yes 1, No 0); a model that always answers the same would score 100% on these; "
        "read their results with care."]
    assert confirmation.report_lines({"n": 2, "Yes": 0, "No": 2, "other": 0})[0].endswith("read their results with care.")
    assert confirmation.report_lines({"n": 3, "Yes": 1, "No": 1, "other": 1}) == ["Confirmation questions: 3 (Yes 1, No 1, other 1)."]
    assert confirmation.report_lines(None) == [] and confirmation.report_lines({"n": 0, "Yes": 0, "No": 0, "other": 0}) == []


def test_the_report_shows_the_yes_no_count_and_its_warning_under_each_group(tmp_path):
    from evaluation import confirmation
    from evaluation.run import ALL, group_of, recommend, write_report
    recs, rows = [], []
    for group in ("FastAPI hand-written", "FastAPI llm-written"):
        mine = [{"corpus": "fastapi", "group": group, "kind": "how-to", "tags": "", "where": "code", "shape": "one place",
                 "top5": x["budget"], **x} for x in _rows({("structure", "hybrid"): [1] * 9 + [0], ("size-500", "BM25"): [0] * 10})]
        rows += mine
        recs += [{"corpus": "fastapi", "group": g, "n": 10, **o}
                 for g in ([group] if group.endswith("llm-written") else [ALL, group])
                 for o in recommend(mine, {("structure", "hybrid"): [25.0], ("size-500", "BM25"): [3.0]})]
    counts = confirmation.counts(confirmation_questions(), group_of)
    write_report(tmp_path / "REPORT.md", "dev", rows, recs, {}, {}, confirmations={"fastapi": counts})
    text = (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    hand, llm = text.split("## FastAPI docs: hand-written")[1], text.split("## FastAPI docs: llm-written")[1]
    assert "Confirmation questions: 3 (Yes 2, No 1).\n" in hand.split("## ")[0] and "care" not in hand.split("## ")[0]
    assert "Confirmation questions: 1 (Yes 1, No 0); a model that always answers the same would score 100%" in llm
    assert "Confirmation questions: 4 (Yes 3, No 1)." in text.split("## FastAPI docs: all")[1].split("## ")[0]   # ALL: summed
    write_report(tmp_path / "plain.md", "dev", rows, recs, {}, {})
    assert "Confirmation" not in (tmp_path / "plain.md").read_text(encoding="utf-8")       # none tagged: no line


def test_a_group_too_small_for_a_section_still_gets_its_confirmation_count(tmp_path):
    from evaluation.run import write_report
    rows = [{"corpus": "fastapi", "group": "FastAPI hand-written", "top5": v, **r} for r, v in
            [(x, x["budget"]) for x in _rows({("size-500", "BM25"): [1, 1, 0]})]]
    write_report(tmp_path / "REPORT.md", "dev", rows, [], {}, {},
                 confirmations={"fastapi": {"FastAPI hand-written": {"n": 3, "Yes": 3, "No": 0, "other": 0}}})
    text = (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    assert "FastAPI hand-written: Confirmation questions: 3 (Yes 3, No 0); a model that always answers the same" in text


def test_the_report_shows_the_count_for_a_grading_check_corpus_too(tmp_path):
    from evaluation.run import write_report
    rows = [{"corpus": "squad", "group": "SQuAD", "top5": v, **r} for r, v in
            [(x, x["budget"]) for x in _rows({("size-500", "BM25"): [1] * 9 + [0]})]]
    write_report(tmp_path / "REPORT.md", "dev", rows, [], {}, {},
                 confirmations={"squad": {"SQuAD": {"n": 2, "Yes": 1, "No": 1, "other": 0}}})
    assert "SQuAD: Confirmation questions: 2 (Yes 1, No 1)." in (tmp_path / "REPORT.md").read_text(encoding="utf-8")


def test_confirmation_questions_get_their_own_tag_table():
    from evaluation.run import in_slice, make_slices
    rows = [{"id": "qw-1", "group": "tool-written", "kind": "comparison", "where": "text", "shape": "several pieces", "tags": "confirmation"},
            {"id": "qw-2", "group": "tool-written", "kind": "comparison", "where": "text", "shape": "several pieces",
             "tags": "paraphrase;confirmation"},
            {"id": "qw-3", "group": "tool-written", "kind": "comparison", "where": "text", "shape": "several pieces", "tags": ""}]
    assert ("tag", "confirmation") in make_slices(rows)
    assert [r["id"] for r in rows if in_slice(r, "tag", "confirmation")] == ["qw-1", "qw-2"]
