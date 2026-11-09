# Answer scores per setup with fake judge replies: no model is called, nothing is paid. Every number is checked by hand.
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


def test_the_real_answers_load_with_their_keys():
    folder = s.ROOT / s.ANSWERS
    if not (folder / "answers.jsonl").exists():
        pytest.skip("results/ is not pushed")
    rows = s.load_answers(s.ANSWERS, "fastapi", "dev")
    assert len(rows) == 675 and len({r["id"] for r in rows}) == 75 and all(r["expected_answer"] for r in rows)
