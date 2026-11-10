# The wording gate for comparison questions and its measurement, on fake JEV replies: no API call, no cost (Kanwal, 2026-11-01).
import json
import math
import sys
from types import SimpleNamespace

import pytest

from evaluation.writer import prompts, wording
from evaluation.writer import wording_measure as wm

ANGLE_KEYS = [wording.key(f, a) for f, angles in wording.ANGLES.items() for a in angles]


class FakeJev:
    """JEV's client: answers each named yes/no question with the probability `says` gives it (missing: not in the reply), and
    fails the first `fail` calls."""
    def __init__(self, says=None, fail=0, tokens=10):
        self.says, self.fail, self.tokens, self.calls = says or {}, fail, tokens, []

    def system_one(self, state, questions):
        self.calls.append((state, questions))
        if len(self.calls) <= self.fail:
            raise RuntimeError("busy")
        got = {k: SimpleNamespace(noul=self.says[k]) for k in questions if k in self.says}
        return SimpleNamespace(answers=got, usage=SimpleNamespace(input_tokens=self.tokens))


def all_say(p, **over):
    return {**{k: p for k in ANGLE_KEYS + ["options_single", "two_asks_single"]}, **over}


# ---------- the tally ----------

@pytest.mark.parametrize("replies, verdict", [
    ([True, True, False], "fault"),            # 2 of 3: a majority
    ([True, False, False], "clear"),
    ([True, True, True], "fault"),
    ([False, False, False], "clear"),
    ([True, False], "undecided"),              # a tie is never a pass or a fail
    ([True, None, None], "undecided"),         # missing replies: no majority either way
    ([False, None, True], "undecided"),
    ([True, True, None], "fault"),             # a majority of all angles, the missing one counted
    ([False, False, None], "clear"),
    ([None, None, None], "undecided"),
    ([], "undecided"),
    ([True], "fault"),                         # the single broad question
    ([None], "undecided"),
])
def test_a_fault_needs_more_than_half_of_its_angles(replies, verdict):
    t = wording.tally(replies)
    assert t["verdict"] == verdict
    assert t["yes"] + t["no"] + t["none"] == len(replies)
    assert t["none"] == sum(r is None for r in replies)


def test_jev_probability_becomes_yes_no_or_no_answer():
    assert wording.answer(0.93) is True and wording.answer(0.07) is False
    assert wording.answer(0.51) is True and wording.answer(0.49) is False
    for p in (0.5, None, math.nan, "0.9", True):
        assert wording.answer(p) is None


# ---------- one question judged ----------

def test_the_angles_are_one_call_with_every_angle_and_the_exact_prompt_file_text():
    state, questions = wording.request("Which is older, A or B?", "angles")
    assert state == {"question": "Which is older, A or B?"}
    assert list(questions) == ANGLE_KEYS + [wording.TAG_KEY] and len(ANGLE_KEYS) == 4      # 3 + 1, chosen by measurement; the tag last
    for f, angles in wording.ANGLE_FILES.items():
        for a, path in angles.items():
            raw = path.read_bytes()
            assert b"\r" not in raw and raw.endswith(b"\n") and raw.count(b"\n") == 1, path.name   # one plain question
            assert questions[wording.key(f, a)] == {"type": "noul", "instructions": raw.decode("utf-8")[:-1]}
            assert raw.decode("utf-8").rstrip().endswith("?"), path.name
    state, single = wording.request("q", "single")
    assert list(single) == ["options_single", "two_asks_single", wording.TAG_KEY]
    with pytest.raises(ValueError):
        wording.request("q", "both")


def test_a_question_judged_by_angles_keeps_every_angle_answer():
    jev = FakeJev(all_say(0.1, options_lists=0.9, options_match=0.8))
    r = wording.judge("Which plate setting built the Alps: compression or collision?", jev)
    assert len(jev.calls) == 1 and r["tokens"] == 10 and r["error"] == ""
    o = r["faults"]["options"]
    assert o["verdict"] == "fault" and (o["yes"], o["no"], o["none"]) == (2, 1, 0)
    assert o["angles"]["lists"] == {"p": 0.9, "answer": "yes"} and o["angles"]["leads"]["answer"] == "no"
    assert r["faults"]["two_asks"]["verdict"] == "clear"
    assert wording.verdict(r) == (False, "wording, gives away its options: yes 2, no 1, no reply 0 of 3 angles")


def test_a_missing_reply_is_counted_and_leaves_the_fault_undecided():
    says = all_say(0.1)
    del says["two_asks_answers"]
    r = wording.judge("q", FakeJev(says))
    t = r["faults"]["two_asks"]
    assert (t["yes"], t["no"], t["none"], t["verdict"]) == (0, 0, 1, "undecided")
    assert t["angles"]["answers"] == {"p": None, "answer": "none"}
    ok, why = wording.verdict(r)
    assert not ok and why.startswith("wording, not decided whether it asks two questions in one: yes 0, no 0, no reply 1")
    says = all_say(0.1)
    del says["options_lists"], says["options_match"]
    t = wording.judge("q", FakeJev(says))["faults"]["options"]
    assert (t["yes"], t["no"], t["none"], t["verdict"]) == (0, 1, 2, "undecided")


def test_a_failed_call_is_retried_then_every_answer_is_missing_and_the_question_rejected():
    jev = FakeJev(all_say(0.1), fail=1)
    assert wording.judge("q", jev)["faults"]["options"]["verdict"] == "clear" and len(jev.calls) == 2
    jev = FakeJev(all_say(0.1), fail=99)
    r = wording.judge("q", jev)
    assert len(jev.calls) == wording.TRIES and r["tokens"] == 0 and r["error"].startswith("RuntimeError")
    assert all(t["none"] == len(t["angles"]) and t["verdict"] == "undecided" for t in r["faults"].values())
    ok, why = wording.verdict(r)
    assert not ok and "not decided" in why and "RuntimeError" in why


def test_a_found_fault_is_named_before_an_undecided_one():
    says = all_say(0.1, two_asks_answers=0.9)
    del says["options_lists"], says["options_match"]
    ok, why = wording.verdict(wording.judge("q", FakeJev(says)))
    assert not ok and why.startswith("wording, asks two questions in one:")


def test_a_clean_question_passes_and_its_summary_shows_every_angle():
    ok, why, r = wording.gate("Which gets hotter in July, Fresno or Jacksonville?", FakeJev(all_say(0.2)))
    assert (ok, why) == (True, "kept")
    s = wording.summary(r)
    assert s.startswith("Wording check (JEV, angles): gives away its options 0 of 3 yes (lists no, match no, leads no)")
    assert "asks two questions in one 0 of 1 yes (answers no)" in s


def test_the_single_version_asks_one_broad_question_per_fault():
    ok, why, r = wording.gate("q", FakeJev(all_say(0.1, two_asks_single=0.8)), method="single")
    assert not ok and why == "wording, asks two questions in one: yes 1, no 0, no reply 0 of 1 single"


def test_the_gate_traces_every_angle(tmp_path, monkeypatch):
    from evaluation.writer import trace
    path = trace.start(tmp_path, "test")
    try:
        wording.gate("q", FakeJev(all_say(0.9)))
    finally:
        trace.stop()
    events = [json.loads(line) for line in open(path, encoding="utf-8")]
    assert [e["event"] for e in events] == ["JEV wording", "comparison wording"]
    assert events[0]["replies"] == {**{k: 0.9 for k in ANGLE_KEYS}, wording.TAG_KEY: None}     # the tag asked, no reply
    assert events[1]["faults"]["options"]["angles"]["match"]["answer"] == "yes"
    assert events[1]["confirmation"] == {"p": None, "answer": "none"}


def test_the_new_prompt_files_are_loaded_by_the_module():
    names = {p.name for angles in wording.ANGLE_FILES.values() for p in angles.values()} | {p.name for p in wording.SINGLE_FILES.values()}
    assert len(names) == 6 and names <= set(prompts.loaded())
    assert not any("two_asks_half" in n or "two_asks_joined" in n for n in prompts.loaded())   # dropped angles never recorded


# ---------- the confirmation tag (DECISIONS 2026-11-09) ----------

def test_the_tag_is_asked_in_the_same_call_with_the_exact_prompt_file_text():
    raw = wording.CONFIRMATION_FILE.read_bytes()
    assert raw == (b"Does the question state a claim and ask the reader to confirm or deny it, so that it can be answered with "
                   b"yes or no?\n")
    jev = FakeJev(all_say(0.1, confirmation=0.8))
    wording.judge("Does X give a pair, while Y gives a string?", jev)
    assert len(jev.calls) == 1
    assert jev.calls[0][1][wording.TAG_KEY] == {"type": "noul", "instructions": raw.decode("utf-8")[:-1]}
    assert wording.CONFIRMATION_FILE.name in prompts.loaded()


@pytest.mark.parametrize("p, answer, tagged", [(0.8, "yes", True), (0.51, "yes", True), (0.2, "no", False), (0.5, "none", False),
                                               (None, "none", False)])
def test_the_tag_reply_tags_on_yes_only_and_never_rejects(p, answer, tagged):
    says = all_say(0.1) if p is None else all_say(0.1, confirmation=p)          # None: the reply leaves the tag out
    ok, why, r = wording.gate("Does X give a pair, while Y gives a string?", FakeJev(says))
    assert (ok, why) == (True, "kept")                                           # the tag never rejects
    assert r["confirmation"] == {"p": p, "answer": answer} and wording.tagged(r) is tagged
    assert wording.summary(r).endswith(f"; states a claim to confirm or deny {answer}.")
    assert set(r["faults"]) == {"options", "two_asks"}                           # not part of either fault's tally


def test_the_tag_does_not_change_a_rejection():
    ok, why, r = wording.gate("q", FakeJev(all_say(0.9, confirmation=0.9)))
    assert not ok and why.startswith("wording, gives away its options") and wording.tagged(r)
    assert all_say(0.9, confirmation=0.1) and not wording.gate("q", FakeJev(all_say(0.9, confirmation=0.1)))[0]


# ---------- the gate wired into the composer ----------

@pytest.fixture
def compose():
    pytest.importorskip("pydantic")
    from evaluation.writer import compose as c
    return c


def fake_mark(jev):
    from collections import Counter
    import threading
    return SimpleNamespace(jev=jev, counting=threading.Lock(), usage=Counter(), failures=Counter())


ROW = {"kind": "comparison", "query": "Which plate setting built the Alps: compression or collision?", "pieces": []}


def test_a_comparison_the_gate_rejects_never_reaches_the_paid_checks(compose, monkeypatch):
    checked = []
    monkeypatch.setattr(compose, "check_composed", lambda *a: checked.append(a) or ({"note": "n"}, "kept"))
    mark = fake_mark(FakeJev(all_say(0.9)))
    built, why = compose.check_row(ROW, [], {}, None, mark)
    assert built is None and why.startswith("wording, gives away its options") and checked == []
    assert mark.usage["jev_calls"] == 1 and mark.usage["jev_in"] == 10


def test_a_comparison_the_gate_passes_is_checked_and_its_note_carries_the_angles(compose, monkeypatch):
    monkeypatch.setattr(compose, "check_composed", lambda *a: ({"question": "q", "note": "Places searched."}, "kept"))
    built, why = compose.check_row(ROW, [], {}, None, fake_mark(FakeJev(all_say(0.1, confirmation=0.1))))
    assert why == "kept" and built["note"].startswith("Places searched. Wording check (JEV, angles):")
    monkeypatch.setattr(compose, "check_composed", lambda *a: (None, "reader check FALSE"))
    assert compose.check_row(ROW, [], {}, None, fake_mark(FakeJev(all_say(0.1, confirmation=0.1)))) == (None, "reader check FALSE")


def built_row(answer="Yes. Both hold."):
    text = "The pair is given. The string is given."
    return {"question": "Does X give a pair, while Y gives a string?", "tags": [], "note": "Places searched.", "gold_mode": "all",
            "expected_answer": answer,
            "gold": [{"doc": "a.txt", "start": 0, "end": 18, "text": text[:18], "piece": 1},
                     {"doc": "b.txt", "start": 0, "end": 20, "text": text[19:], "piece": 2}]}, {"a.txt": text[:18], "b.txt": text[19:]}


def test_a_tagged_comparison_is_kept_with_the_tag_when_its_key_passes(compose, monkeypatch):
    row, corpus = built_row()
    monkeypatch.setattr(compose, "check_composed", lambda *a: (row, "kept"))
    built, why = compose.check_row(ROW, [], corpus, None, fake_mark(FakeJev(all_say(0.1, confirmation=0.9))))
    assert why == "kept" and built["tags"] == ["confirmation"]
    assert "states a claim to confirm or deny yes" in built["note"] and built["note"].endswith("Confirmation question: Yes.")
    assert row["tags"] == []                                                     # the checked row is not changed in place
    built, why = compose.check_row(ROW, [], corpus, None, fake_mark(FakeJev(all_say(0.1, confirmation=0.2))))
    assert why == "kept" and built["tags"] == [] and "Confirmation question" not in built["note"]
    built, why = compose.check_row(ROW, [], corpus, None, fake_mark(FakeJev(all_say(0.1))))       # no reply: rejected, counted
    assert built is None and why == "confirmation: not decided whether it is a confirmation question"


def test_a_tagged_comparison_with_a_wrong_key_is_rejected_and_counted(compose, monkeypatch):
    row, corpus = built_row("Maybe.")
    monkeypatch.setattr(compose, "check_composed", lambda *a: (row, "kept"))
    mark = fake_mark(FakeJev(all_say(0.1, confirmation=0.9)))
    pool = SimpleNamespace(map=lambda f, xs: [f(x) for x in xs])
    kept, log = compose.check_rows([ROW], lambda r: compose.check_row(r, [], corpus, None, mark), pool)
    assert kept == [] and log[0]["outcome"] == "confirmation: answer is not a yes or no"
    untagged = fake_mark(FakeJev(all_say(0.1, confirmation=0.1)))               # the same key, untagged: no confirmation check
    assert compose.check_row(ROW, [], corpus, None, untagged)[1] == "kept"


def test_a_rejected_or_failed_comparison_never_reaches_the_confirmation_checks(compose, monkeypatch):
    monkeypatch.setattr(compose, "confirmation_key", lambda *a: pytest.fail("checked a row that was not kept"))
    monkeypatch.setattr(compose, "check_composed", lambda *a: (None, "reader check FALSE"))
    assert compose.check_row(ROW, [], {}, None, fake_mark(FakeJev(all_say(0.1, confirmation=0.9)))) == (None, "reader check FALSE")
    assert compose.check_row(ROW, [], {}, None, fake_mark(FakeJev(all_say(0.9, confirmation=0.9))))[0] is None


def test_other_kinds_skip_the_gate(compose, monkeypatch):
    monkeypatch.setattr(compose, "check_composed", lambda *a: (None, "checked"))
    jev = FakeJev(all_say(0.9))
    assert compose.check_row({**ROW, "kind": "spread"}, [], {}, None, fake_mark(jev)) == (None, "checked")
    assert jev.calls == []


def test_a_failed_jev_call_is_counted_as_a_failure(compose, monkeypatch):
    monkeypatch.setattr(compose, "check_composed", lambda *a: ({"note": ""}, "kept"))
    mark = fake_mark(FakeJev(fail=99))
    built, why = compose.check_row(ROW, [], {}, None, mark)
    assert built is None and "not decided" in why and mark.failures["wording RuntimeError"] == 1


def test_a_rejected_row_is_dropped_and_counted_in_the_log(compose, monkeypatch):
    monkeypatch.setattr(compose, "check_composed", lambda *a: ({"question": a[0]["query"], "note": ""}, "kept"))
    mark = fake_mark(FakeJev(all_say(0.1)))
    bad = {**ROW, "query": "Does X do this, or does Y do that?"}
    jev = mark.jev

    def says(state, questions):
        p = 0.9 if state["question"] == bad["query"] else 0.1
        return FakeJev({k: (p if k.startswith("two_asks") else 0.1) for k in questions}).system_one(state, questions)
    jev.system_one = says
    rows = [ROW, bad, {**ROW, "kind": "spread", "query": "What are the ways?"}]
    pool = SimpleNamespace(map=lambda f, xs: [f(x) for x in xs])
    kept, log = compose.check_rows(rows, lambda r: compose.check_row(r, [], {}, None, mark), pool)
    assert [k["question"] for k in kept] == [ROW["query"], "What are the ways?"]
    assert [x["outcome"].split(":")[0] for x in log] == ["kept", "wording, asks two questions in one", "kept"]
    assert log[1]["question"] == bad["query"] and log[1]["recipe"] == "composed-comparison"


# ---------- the measurement ----------

def ref_row(ref, question, options, two_asks):
    return {"ref": ref, "question": question, "options": options, "options_words": "w" if options != "not stated" else "",
            "two_asks": two_asks, "two_asks_words": "w" if two_asks != "not stated" else ""}


REF = [ref_row("r1", "Give away?", "yes", "not stated"), ref_row("r2", "Fine?", "no", "no"),
       ref_row("r3", "Unlabeled?", "not stated", "not stated"), ref_row("r4", "Two in one?", "not stated", "yes")]


@pytest.fixture
def ref_file(tmp_path):
    path = tmp_path / "ref.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in REF), encoding="utf-8")
    return path


def test_rows_with_no_review_label_are_left_out(ref_file):
    every, used = wm.load(ref_file)
    assert len(every) == 4 and [r["ref"] for r in used] == ["r1", "r2", "r4"]


def test_a_label_other_than_yes_no_or_not_stated_is_refused(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(ref_row("x", "q", "maybe", "no")) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        wm.load(path)


def test_counts_keep_undecided_apart():
    c = wm.counts([("yes", "fault"), ("yes", "clear"), ("yes", "undecided"), ("no", "fault"), ("no", "clear"), ("no", "clear")])
    assert c == {"labeled": 6, "agree": 3, "caught": 1, "missed": 1, "false_alarm": 1, "cleared": 2, "undecided": 1}


def says_by_question(table):
    class Jev(FakeJev):
        def system_one(self, state, questions):
            self.calls.append((state, questions))
            p = table[state["question"]]
            return SimpleNamespace(answers={k: SimpleNamespace(noul=p(k)) for k in questions if p(k) is not None},
                                   usage=SimpleNamespace(input_tokens=7))
    return Jev()


def test_the_measurement_reports_agreement_per_fault_and_version(ref_file, tmp_path):
    _, rows = wm.load(ref_file)
    jev = says_by_question({
        # r1 (options yes): the single question misses it, two of three angles catch it
        "Give away?": lambda k: {"options_single": 0.2, "options_lists": 0.9, "options_match": 0.8}.get(k, 0.1),
        # r2 (both no): the single options question gives a false alarm; one angle has no reply, the other two say no
        "Fine?": lambda k: {"options_single": 0.7, "options_leads": None}.get(k, 0.1),
        # r4 (two asks yes): both versions catch it
        "Two in one?": lambda k: 0.9 if k.startswith("two_asks") else 0.1,
    })
    save = tmp_path / "replies.jsonl"
    records = wm.measure(rows, jev, save=save)
    assert len(jev.calls) == 6 and len(open(save, encoding="utf-8").readlines()) == 3
    lines, table = wm.report(records)
    o, t = table["options"], table["two_asks"]
    assert o["single"] == {"labeled": 2, "agree": 0, "caught": 0, "missed": 1, "false_alarm": 1, "cleared": 0, "undecided": 0}
    assert o["angles"] == {"labeled": 2, "agree": 2, "caught": 1, "missed": 0, "false_alarm": 0, "cleared": 1, "undecided": 0}
    assert o["angle leads"]["undecided"] == 1 and o["angle lists"]["caught"] == 1
    assert t["single"]["labeled"] == 2 and t["single"]["agree"] == 2 and t["angles"]["agree"] == 2
    text = "\n".join(lines)
    assert "gives away its options: 1 questions the review names it in, 1 it says are fine" in text
    assert "single 3 calls, 21 input tokens" in text and "angles 3 calls, 21 input tokens" in text


def test_the_dry_run_prints_the_exact_requests_and_calls_nothing(ref_file, monkeypatch, capsys):
    import evaluation.env
    monkeypatch.setattr(evaluation.env, "load_env", lambda: pytest.fail("the dry run must not load keys"))
    monkeypatch.setitem(sys.modules, "typesafe_sdk", None)              # importing the client would fail the test
    monkeypatch.setattr(sys, "argv", ["wording_measure", "--reference", str(ref_file), "--dry-run", "--limit", "1"])
    wm.main()
    out = capsys.readouterr().out
    assert "4 reviewed comparison questions, 1 with a review label used here" in out
    assert "== r1" in out and "== r2" not in out
    for text in [t for angles in wording.ANGLES.values() for t in angles.values()] + [t["single"] for t in wording.SINGLE.values()]:
        assert text in out
    assert "Would make 2 JEV calls" in out and "Nothing was called." in out


def test_the_reference_file_holds_only_reviewer_labels_with_their_words():
    if not wm.REFERENCE.exists():
        pytest.skip("the reference file is local only (it quotes local review notes)")
    every, used = wm.load(wm.REFERENCE)
    assert every and used
    for r in every:
        for f in wording.NAMES:
            assert bool(r[f + "_words"]) == (r[f] != "not stated"), r["ref"]


# ---------- the checker exam (DECISIONS 2026-11-09, "An exam for the checkers") ----------

from evaluation.writer import exam  # noqa: E402

EXAM_ROWS = [  # ref, question, two_asks (exam file); confirmation, hands_values (labels file)
    ("review1-fastapi-qw-001", "Does X do a, or does Y do b?", "yes", "no", "no"),
    ("review2-squad-qw-004", "Which is older, A or B?", "no", "no", "no"),
    ("review3-squad-qw-002", "Is A older than B, which formed in 1900?", "not stated", "yes", "yes"),
    ("cmp4-squad-01", "Does A hold more than B?", "no", "yes", "no"),
    ("cmp4-squad-02", "Which hosted more fairs, or did C last longer?", "yes", "no", "not stated"),
]


@pytest.fixture
def exam_files(tmp_path, monkeypatch):
    e, l = tmp_path / "checker_exam.jsonl", tmp_path / "checker_exam_v2_labels.jsonl"
    e.write_text("".join(json.dumps({"ref": r, "question": q, "two_asks": t, "gives_away": "no"}) + "\n"
                         for r, q, t, _, _ in EXAM_ROWS), encoding="utf-8")
    l.write_text("".join(json.dumps({"ref": r, "confirmation": c, "hands_values": h}) + "\n"
                         for r, _, _, c, h in reversed(EXAM_ROWS)), encoding="utf-8")       # joined by ref, not by order
    monkeypatch.setattr(exam, "EXAM", e)
    monkeypatch.setattr(exam, "LABELS", l)
    return e, l


def test_the_exam_joins_both_label_files_by_ref_and_splits_reviews_from_cmp4(exam_files):
    rows = exam.load()
    assert [r["part"] for r in rows] == ["reviews 1-3"] * 3 + ["cmp4"] * 2
    assert rows[2]["labels"] == {"confirmation": "yes", "hands_values": "yes", "two_asks": "not stated"}


def test_the_exam_says_clearly_when_a_local_file_is_missing(exam_files, tmp_path, monkeypatch):
    monkeypatch.setattr(exam, "LABELS", tmp_path / "nowhere.jsonl")
    with pytest.raises(SystemExit) as stop:
        exam.load()
    assert "needs these local files" in str(stop.value) and "nowhere.jsonl" in str(stop.value)


def test_the_exam_refuses_a_question_without_labels_or_a_bad_label(exam_files):
    e, l = exam_files
    l.write_text("".join(line for line in open(l, encoding="utf-8") if "cmp4-squad-01" not in line), encoding="utf-8")
    with pytest.raises(SystemExit, match="cmp4-squad-01 has no row"):
        exam.load()
    l.write_text(json.dumps({"ref": "x", "confirmation": "maybe", "hands_values": "no"}) + "\n", encoding="utf-8")
    e.write_text(json.dumps({"ref": "x", "question": "q", "two_asks": "no"}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="confirmation is 'maybe'"):
        exam.load()


def test_the_exam_asks_the_production_gate_once_per_question_and_scores_each_label(exam_files):
    jev = says_by_question({
        # a two-in-one question: caught; tagged by mistake (wrongly flagged)
        EXAM_ROWS[0][1]: lambda k: {"two_asks_answers": 0.9, "confirmation": 0.9}.get(k, 0.1),
        # clean on every label
        EXAM_ROWS[1][1]: lambda k: 0.1,
        # a confirmation question that hands over a value: the tag misses it (no reply), the options angles catch it
        EXAM_ROWS[2][1]: lambda k: None if k == "confirmation" else 0.9 if k.startswith("options") else 0.1,
        # cmp4: confirmation caught; the options angles wrongly flag it
        EXAM_ROWS[3][1]: lambda k: 0.9 if k in ("confirmation", "options_lists", "options_match") else 0.1,
        # cmp4: two asks missed
        EXAM_ROWS[4][1]: lambda k: 0.1,
    })
    records = exam.sit(exam.load(), jev)
    assert len(jev.calls) == 5
    state, questions = jev.calls[0]
    assert (state, questions) == wording.request(EXAM_ROWS[0][1], wording.METHOD)      # the exact production request
    lines, t = exam.report(records)
    pick = lambda c: (c["labeled"], c["agree"], c["caught"], c["missed"], c["false_alarm"], c["undecided"])
    assert pick(t["confirmation"]["reviews 1-3"]) == (3, 1, 0, 0, 1, 1)
    assert pick(t["confirmation"]["cmp4"]) == (2, 2, 1, 0, 0, 0)
    assert pick(t["hands_values"]["reviews 1-3"]) == (3, 3, 1, 0, 0, 0)
    assert pick(t["hands_values"]["cmp4"]) == (1, 0, 0, 0, 1, 0)                        # "not stated" left out
    assert pick(t["two_asks"]["reviews 1-3"]) == (2, 2, 1, 0, 0, 0)
    assert pick(t["two_asks"]["cmp4"]) == (2, 1, 0, 1, 0, 0)
    text = "\n".join(lines)
    assert "wrongly flagged" in text and "reviews 1-3" in text and "JEV: 5 calls, 35 input tokens" in text


def test_the_exam_dry_run_prints_the_exact_requests_and_calls_nothing(exam_files, monkeypatch, capsys):
    import evaluation.env
    monkeypatch.setattr(evaluation.env, "load_env", lambda: pytest.fail("the dry run must not load keys"))
    monkeypatch.setitem(sys.modules, "typesafe_sdk", None)              # importing the client would fail the test
    monkeypatch.setattr(sys, "argv", ["exam", "--dry-run"])
    exam.main()
    out = capsys.readouterr().out
    assert "5 exam questions: 3 reviews 1-3, 2 cmp4" in out and "== cmp4-squad-02 (cmp4)" in out
    for text in [t for angles in wording.ANGLES.values() for t in angles.values()] + [wording.CONFIRMATION]:
        assert text in out
    assert "Would make 5 JEV calls" in out and "Nothing was called." in out
