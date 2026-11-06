# The composer on fake replies: no API call, no cost (Kanwal, 2026-11-01). Generic examples, not code names (Kanwal, 2026-11-04).
from types import SimpleNamespace

import pytest

pytest.importorskip("pydantic")

from evaluation.writer import compose as c                # noqa: E402

BOOK = "# Books\n\nThe novel Silent River was written by Jane Holt in 1950, and it sold well."
LIFE = "# People\n\nJane Holt was born in Lisbon and later moved to Paris to teach."
CORPUS = {"books.txt": BOOK, "people.txt": LIFE}
SECS = [{"doc": d, "start": 0, "end": len(t), "text": t} for d, t in CORPUS.items()]


def pooled(pid, doc, query, answer, names, quote):
    text = CORPUS[doc]
    a = text.index(quote)
    return {"id": pid, "query": query, "answer": answer, "persona": "Student", "doc": doc, "sec_start": 0,
            "span": {"doc": doc, "start": a, "end": a + len(quote), "text": quote}, "names": names}


Q1 = pooled("p1", "books.txt", "Who wrote the novel Silent River?", "Jane Holt.", ["Jane Holt"], "written by Jane Holt")
Q2 = pooled("p2", "people.txt", "Where was Jane Holt born?", "Lisbon.", ["Jane Holt", "Lisbon"], "born in Lisbon")


def test_a_name_matches_whole_words_in_any_case():
    assert c.has("Jane", "jane's book") and not c.has("Jane", "Janet wrote it")


def test_a_name_in_too_many_sections_is_too_common_to_link():
    texts = ["the Company pays"] * 10 + ["Jane Holt"] + ["other"] * 89
    assert c.hubs({"the Company", "Jane Holt"}, texts) == {"the Company"}


def test_a_chain_links_an_answer_to_a_question_on_another_page_that_asks_about_it():
    links = c.exact_chains([Q1, Q2])
    assert [(a["id"], b["id"], n) for a, b, n in links] == [("p1", "p2", "Jane Holt")]


def test_no_chain_when_question_1_already_names_the_thing_or_question_2_only_returns_it():
    named_in_q1 = {**Q1, "query": "When did Jane Holt write Silent River?"}
    assert c.exact_chains([named_in_q1, Q2]) == []
    only_name = {**Q2, "answer": "Jane Holt."}
    assert c.exact_chains([Q1, only_name]) == []
    same_page = {**Q2, "doc": "books.txt"}
    assert c.exact_chains([Q1, same_page]) == []


def fake_mark(verdict="TRUE"):
    def span_at(sec, quote, corpus):
        pos = corpus[sec["doc"]].find(quote) if quote else -1
        return {"doc": sec["doc"], "start": pos, "end": pos + len(quote), "text": quote} if pos >= 0 else None
    return SimpleNamespace(span_at=span_at, reader_check=lambda q, a, s: (verdict, "quote"))


def test_a_pool_question_is_proven_only_with_its_quote_in_the_file_and_a_true_answer():
    rows = [{"query": "Who wrote Silent River?", "answer": "Jane Holt.", "quote": "written by Jane Holt", "contexts": [BOOK], "length": "short"},
            {"query": "Who wrote it?", "answer": "Jane.", "quote": "written by J. Holt", "contexts": [BOOK], "length": "short"},
            {"skip": True, "contexts": [BOOK]}]
    proven, outcomes = c.prove(rows, SECS, CORPUS, {BOOK: ["Jane Holt", "Silent River", "1950"]}, set(), fake_mark())
    assert outcomes == ["proven", "quote not in the file", "writer skipped"]
    assert proven[0]["names"] == ["Jane Holt"]                     # named in the answer or its quote, not the whole section
    assert c.prove(rows[:1], SECS, CORPUS, {}, set(), fake_mark("NOT GIVEN"))[1] == ["reader check failed"]
    assert c.prove(rows[:1], SECS, CORPUS, {}, set(), fake_mark(), over=lambda: True)[1] == ["not checked: budget reached"]


def test_a_confirmed_link_must_quote_words_really_in_question_2():
    yes = lambda words: (lambda system, user, schema: c.Link(yes=True, quote=words))
    assert c.confirm_chain(Q1, Q2, "Jane Holt", yes("Jane Holt"), "") == "Jane Holt"
    assert c.confirm_chain(Q1, Q2, "Jane Holt", yes("the author"), "") == ""
    assert c.confirm_chain(Q1, Q2, "Jane Holt", lambda *a: c.Link(yes=False, quote="Jane Holt"), "") == ""


def test_pieces_for_a_need_drop_repeats_and_need_two_files():
    a, b, d = {"doc": "x", "answer": "A"}, {"doc": "x", "answer": "A again"}, {"doc": "y", "answer": "B"}
    no_repeats = lambda *args: c.Repeats(numbers=[])
    assert c.pick_pieces("need", [a, b], no_repeats, "") == []                         # one file only
    got = c.pick_pieces("need", [a, b, d], lambda *args: c.Repeats(numbers=[2]), "")
    assert got == [a, d]


def test_the_writer_sees_both_questions_for_a_chain_and_only_the_parts_for_a_spread_question():
    import random
    who, length, text = c.compose_inputs({"kind": "chain", "persona": "Student", "words": "Jane Holt", "pieces": [Q1, Q2]}, random.Random(1))
    assert "Question 1: Who wrote" in text and "Question 2: Where was" in text and length in ("medium", "long")
    _, _, text = c.compose_inputs({"kind": "spread", "persona": "Student", "need": "learn about her", "pieces": [Q1, Q2]}, random.Random(1))
    assert "The need: learn about her" in text and "Lisbon." in text and "Question 1" not in text


def checked(query, mark, kind="chain"):
    row = {"kind": kind, "name": "Jane Holt", "description": "the author of Silent River", "query": query, "length": "long",
           "persona": "Student", "pieces": [Q1, Q2]}
    return c.check_composed(row, SECS, CORPUS, SimpleNamespace(map=lambda f, xs: [f(x) for x in xs]), mark)


def full_mark(**over):
    m = dict(writer_voice=lambda t: False, says_silent=lambda t: False, real_question=lambda q: True, alone_answers=lambda q, h: False,
             natural_pair=lambda q, h: True, real_chain=lambda q, h: True, absent=lambda *a, **k: (True, "none"),
             expected=lambda q, s: "Lisbon.", reader_check=lambda q, a, s: ("TRUE", "q"),
             find_copies=lambda q, spans, home, secs, corpus, pool: ([[] for _ in spans], "note"),
             piece_copies=lambda q, s, cps, pool, secs, a: cps, dedupe=lambda g: g,
             spread_out=lambda r: len({g["doc"] for g in r["gold"]}) > 1)
    m.update(over)
    return SimpleNamespace(**m)


def test_a_composed_chain_keeps_the_proven_pieces_as_its_key():
    built, why = checked("Where was the author of Silent River born?", full_mark())
    assert why == "kept" and built["kind"] == "chained" and built["gold_mode"] == "all"
    assert [(g["doc"], g["text"], g["piece"]) for g in built["gold"]] == [("books.txt", "written by Jane Holt", 1),
                                                                          ("people.txt", "born in Lisbon", 2)]


def test_a_composed_chain_is_rejected_when_the_name_is_left_in_or_a_check_fails():
    assert checked("Where was Jane Holt, author of Silent River, born?", full_mark())[1] == "chain: the linking name is still in the question"
    assert checked("Where was the author of Silent River born?", full_mark(alone_answers=lambda q, h: True))[1].startswith("not really several")
    assert checked("Where was the author of Silent River born?", full_mark(real_chain=lambda q, h: False))[1].startswith("not a chain")
    assert checked("Where was the author of Silent River born?", full_mark(absent=lambda *a, **k: (False, "x")))[1].startswith("description fits")
    assert checked("Where was the author of Silent River born?", full_mark(spread_out=lambda r: False))[1] == "one file holds every piece"


def test_a_spread_question_skips_the_chain_checks():
    built, why = checked("What is known about the writer Jane Holt?", full_mark(real_chain=lambda q, h: False), kind="spread")
    assert why == "kept" and built["kind"] == "list"
