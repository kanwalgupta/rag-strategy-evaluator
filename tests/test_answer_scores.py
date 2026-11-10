# Answer scores per setup with fake judge replies: no model is called, nothing is paid. Every number is checked by hand.
import json
import sys

import pytest

from evaluation import answer_scores as s
from evaluation.judge import Correct, Faithful, Spend

P = [{"doc": "a.md", "start": 0, "end": 10, "text": "Use Depends."}]


def row(item, qid, setup=("size-500", "BM25"), answerable=True, found=True, answer="a"):
    return {"item": item, "id": qid, "question": "q", "answer": answer, "expected_answer": "k", "passages": P,
            "chunking": setup[0], "method": setup[1], "answerable": answerable, "found": found if answerable else None}


def verdict(f, c):
    return {"faithful": f, "correct": c}


def test_good_needs_faithful_and_correct():
    assert s.good(verdict("yes", "correct")) == 1
    assert s.good(verdict("no", "correct")) == 0 and s.good(verdict("yes", "partly")) == 0
    assert s.good(verdict("yes", None)) is None and s.good(None) is None


def test_per_setup_shares_by_hand():
    rows = [row(1, "a"), row(2, "b"), row(3, "c", found=False), row(4, "d", answerable=False)]
    v = {1: verdict("yes", "correct"), 2: verdict("no", "correct"), 3: verdict("yes", "partly"), 4: None}
    bm = next(t for t in s.per_setup(rows, v) if t["setup"] == "size-500 + BM25")
    # judged 1, 2, 3 (4 has no verdict): good 1 of 3, correct 2 of 3, partly 1 of 3, faithful 2 of 3; found 2 of 3 answerable
    assert (bm["answers"], bm["judged"]) == (4, 3)
    assert (bm["good"], bm["correct"], bm["partly"], bm["wrong"]) == (pytest.approx(1 / 3), pytest.approx(2 / 3), pytest.approx(1 / 3), 0)
    assert bm["faithful"] == pytest.approx(2 / 3) and bm["found"] == pytest.approx(2 / 3)
    traps = next(t for t in s.per_setup(rows, v, answerable=False) if t["setup"] == "size-500 + BM25")
    assert (traps["answers"], traps["judged"], traps["good"], traps["found"]) == (1, 0, None, None)
    assert len(s.per_setup(rows, v)) == 9


def test_compare_to_best_is_paired_on_shared_questions():
    a, b = ("size-500", "BM25"), ("structure", "hybrid")
    rows = [row(i, f"q{i}", a) for i in range(1, 11)] + [row(10 + i, f"q{i}", b) for i in range(1, 11)]
    v = {i: verdict("yes", "correct") for i in range(1, 11)}                        # setup a: 10 of 10 good
    v.update({10 + i: verdict("yes", "correct" if i <= 2 else "wrong") for i in range(1, 11)})   # setup b: 2 of 10
    best, gaps = s.compare_to_best(rows, v, s.per_setup(rows, v))
    assert best == "size-500 + BM25"
    g = next(x for x in gaps if x["setup"] == "structure + hybrid")
    assert g["questions"] == 10 and g["gap"] == pytest.approx(0.8) and g["clearly_worse"]
    v.update({10 + i: verdict("yes", "correct" if i <= 9 else "wrong") for i in range(1, 11)})   # b: 9 of 10, one question apart
    g = next(x for x in s.compare_to_best(rows, v, s.per_setup(rows, v))[1] if x["setup"] == "structure + hybrid")
    assert g["gap"] == pytest.approx(0.1) and g["low"] <= 0 and not g["clearly_worse"]       # lower, but could be luck


def fake_ask(faithful_reply, correct_verdict):
    def ask(model, system, user, schema):
        return faithful_reply if schema is Faithful else Correct(points=[], reasoning="r", verdict=correct_verdict)
    return ask


def test_judge_all_one_judgment_each_skips_failed_answers_and_stops_at_budget():
    rows = [row(1, "a"), row(2, "b", answer=None), row(3, "c")]
    calls = []

    def ask(model, system, user, schema):
        calls.append(schema)
        return Faithful(claims=[]) if schema is Faithful else Correct(points=[], reasoning="r", verdict="correct")
    v = s.judge_all(ask, rows, "x", budget=5, spend=Spend())
    assert v[2] is None and v[1]["correct"] == "correct" and len(v[1]["runs"]) == 1
    assert len(calls) == 4                                                          # 2 answers x (faithful + correct)
    spent = Spend()
    spent.add("gemini-4-argon", 10**7, 0)                                            # $20 already spent
    assert all(x is None for x in s.judge_all(ask, rows, "x", budget=5, spend=spent).values())


def test_repeat_check_counts_matches():
    rows = [row(i, f"q{i}") for i in range(1, 21)]
    first = {i: verdict("yes", "correct") for i in range(1, 21)}
    same = s.repeat_check(fake_ask(Faithful(claims=[]), "correct"), rows, first, "x", share=0.1)
    assert (same["n"], same["faithful_match"], same["correct_match"]) == (2, 1.0, 1.0)
    flipped = s.repeat_check(fake_ask(Faithful(claims=[]), "wrong"), rows, first, "x", share=0.1)
    assert (flipped["faithful_match"], flipped["correct_match"]) == (1.0, 0.0)


def test_report_warns_below_the_bar(tmp_path):
    rows = [row(1, "a")]
    v = {1: verdict("yes", "correct")}
    s.report(rows, v, {"n": 10, "faithful_match": 0.95, "correct_match": 0.8}, Spend(), tmp_path, "x")
    text = (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    assert "**Warning:** below 90%" in text and "| size-500 + BM25 | 1 | 1 | 100% |" in text
    s.report(rows, v, {"n": 10, "faithful_match": 0.95, "correct_match": 0.95}, Spend(), tmp_path, "x")
    assert "Warning" not in (tmp_path / "REPORT.md").read_text(encoding="utf-8")


def counting_ask(refuse_after=None):
    """A fake judge that counts its calls and, after `refuse_after` calls, answers like an empty account."""
    calls = []

    def ask(model, system, user, schema):
        if refuse_after is not None and len(calls) >= refuse_after:
            raise s.AccountError("HTTP 429: monthly spending cap")
        calls.append(schema)
        return Faithful(claims=[]) if schema is Faithful else Correct(points=[], reasoning="r", verdict="correct")
    return ask, calls


def test_a_stopped_run_keeps_every_paid_verdict_and_a_resume_pays_only_for_the_rest(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "AT_ONCE", 1)                   # one answer at a time, so the stop point is fixed
    rows = [row(i, f"q{i}") for i in range(1, 21)]
    path = tmp_path / "verdicts.jsonl"
    ask, calls = counting_ask(refuse_after=12)          # the account runs dry after 6 answers (2 calls each)
    stopped = []
    first = s.judge_all(ask, rows, "x", budget=5, spend=Spend(), done=s.saved(path), save=s.saver(path, rows), stopped=stopped)
    paid = {i for i, v in first.items() if s.good(v) is not None}
    assert stopped == ["HTTP 429: monthly spending cap"]   # asked once more after the money ran out, then no more
    assert len(paid) == 6 and set(s.saved(path)) == paid   # every verdict paid for is on disk
    ask, calls = counting_ask()
    second = s.judge_all(ask, rows, "x", budget=5, spend=Spend(), done=s.saved(path), save=s.saver(path, rows))
    assert len(calls) == 2 * 14                             # only the 14 missing answers are asked
    assert all(s.good(v) == 1 for v in second.values()) and len(s.saved(path)) == 20


def test_the_resumed_repeat_check_picks_the_same_answers_and_reuses_them(tmp_path):
    rows = [row(i, f"q{i}") for i in range(1, 41)]
    verdicts = {i: verdict("yes", "correct") for i in range(1, 41)}
    path = tmp_path / "repeat_verdicts.jsonl"
    ask, calls = counting_ask()
    first = s.repeat_check(ask, rows, verdicts, "x", share=0.1, done=s.saved(path), save=s.saver(path, rows))
    assert first["n"] == 4 and len(calls) == 8
    ask, calls = counting_ask()
    again = s.repeat_check(ask, rows, verdicts, "x", share=0.1, done=s.saved(path), save=s.saver(path, rows))
    assert again["items"] == first["items"] and calls == []


def test_saved_skips_unjudged_lines_and_the_last_line_wins(tmp_path):
    path = tmp_path / "verdicts.jsonl"
    lines = [{"item": 1, "verdict": None}, {"item": 2, "verdict": verdict("yes", None)},
             {"item": 3, "verdict": verdict("no", "wrong")}, {"item": 3, "verdict": verdict("yes", "correct")}]
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    assert s.saved(path) == {3: verdict("yes", "correct")} and s.saved(tmp_path / "none.jsonl") == {}


def test_estimate_and_folder_spend_by_hand(tmp_path):
    rows = [row(i, f"q{i}") for i in range(1, 21)] + [row(21, "q21", answer=None)]
    todo, repeats, dollars = s.estimate(rows, done={1: 1, 2: 1}, repeats_done={1: 1}, share=0.1)
    assert (todo, repeats) == (18, 1) and dollars == pytest.approx(19 * s.COST_PER_ANSWER)
    (tmp_path / "traces").mkdir()
    events = [{"event": "judge", "model": "gemini-4-argon", "tokens_in": 1_000_000, "tokens_out": 0},
              {"event": "judge call failed", "model": "gemini-4-argon"},
              {"event": "judge", "model": "gemini-4-argon", "tokens_in": 0, "tokens_out": 100_000}]
    (tmp_path / "traces" / "a.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    assert s.folder_spend(tmp_path).dollars() == pytest.approx(2.0 + 1.0)        # $2 per million in, $10 per million out


def test_main_stops_on_an_empty_account_then_resumes(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "AT_ONCE", 1)
    rows = [row(i, f"q{i}", setup) for i, setup in enumerate(s.setups(), 1)]    # one answer per setup
    monkeypatch.setattr(s, "load_answers", lambda *a: rows)
    ask, calls = counting_ask(refuse_after=6)
    monkeypatch.setattr(s, "make_ask", lambda spend: ask)
    argv = ["answer_scores", "--resume", str(tmp_path), "--budget", "5", "--repeat-share", "0.2"]
    monkeypatch.setattr(sys, "argv", argv)
    try:
        with pytest.raises(SystemExit, match="STOPPED"):
            s.main()
    finally:
        s.trace.stop()
    report = (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    assert "## Stopped early" in report and "spending cap" in report and len(s.saved(tmp_path / "verdicts.jsonl")) == 3
    ask, calls = counting_ask()
    monkeypatch.setattr(s, "make_ask", lambda spend: ask)
    try:
        s.main()
    finally:
        s.trace.stop()
    assert len(calls) == 2 * (6 + 2)                        # the 6 missing answers and the 2 repeat-check answers
    report = (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    assert "Stopped" not in report and "2 answers judged a second time" in report


def test_full_mode_judges_three_times_takes_the_majority_and_skips_the_repeat_check(tmp_path, monkeypatch):
    monkeypatch.setattr(s, "AT_ONCE", 1)
    rows = [row(i, f"q{i}", setup) for i, setup in enumerate(s.setups(), 1)]
    monkeypatch.setattr(s, "load_answers", lambda *a: rows)
    grades = iter(["correct", "partly", "correct"] * 9)                  # each answer: correct, partly, correct

    def ask(model, system, user, schema):
        return Faithful(claims=[]) if schema is Faithful else Correct(points=[], reasoning="r", verdict=next(grades))
    monkeypatch.setattr(s, "make_ask", lambda spend: ask)
    monkeypatch.setattr(sys, "argv", ["answer_scores", "--resume", str(tmp_path), "--budget", "5", "--mode", "full"])
    try:
        s.main()
    finally:
        s.trace.stop()
    done = s.saved(tmp_path / "verdicts.jsonl", repeats=3)
    assert len(done) == 9 and all(len(v["runs"]) == 3 and v["correct"] == "correct" for v in done.values())
    assert not (tmp_path / "repeat_verdicts.jsonl").exists()
    report = (tmp_path / "REPORT.md").read_text(encoding="utf-8")
    assert "3 judgments per answer, the majority counts (full mode)" in report
    assert "Same faithful and correct verdict in all 3 runs: 0% of 9" in report and "Not run in full mode" in report
    # a fast run's verdicts (one judgment) don't count as done for a full run, so a full resume judges them again
    assert s.saved(tmp_path / "verdicts.jsonl", repeats=3) and not s.saved(tmp_path / "none.jsonl", repeats=3)
    fast = [{"item": 1, "verdict": {**verdict("yes", "correct"), "runs": [{}]}}]
    (tmp_path / "fast.jsonl").write_text(json.dumps(fast[0]) + "\n", encoding="utf-8")
    assert s.saved(tmp_path / "fast.jsonl") and not s.saved(tmp_path / "fast.jsonl", repeats=3)


def test_the_estimate_counts_three_judgments_in_full_mode():
    rows = [row(i, f"q{i}") for i in range(1, 11)]
    assert s.estimate(rows, {}, {}, share=0.1, mode="full") == (10, 0, pytest.approx(30 * s.COST_PER_ANSWER))
    assert s.estimate(rows, {}, {}, share=0.1, mode="fast") == (10, 1, pytest.approx(11 * s.COST_PER_ANSWER))


def test_the_real_answers_load_with_their_keys():
    folder = s.ROOT / s.ANSWERS
    if not (folder / "answers.jsonl").exists():
        pytest.skip("results/ is not pushed")
    rows = s.load_answers(s.ANSWERS, "fastapi", "dev")
    assert len(rows) == 675 and len({r["id"] for r in rows}) == 75 and all(r["expected_answer"] for r in rows)
