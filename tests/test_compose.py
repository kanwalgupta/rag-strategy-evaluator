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


def test_a_confirmed_link_must_quote_words_really_in_question_2_and_is_judged_with_both_passages():
    sent = []

    def yes(words):
        def ask(system, user, schema):
            sent.append(user)
            return c.Link(yes=True, quote=words)
        return ask
    assert c.confirm_chain(Q1, Q2, "Jane Holt", yes("Jane Holt"), "", BOOK, LIFE) == "Jane Holt"
    assert "Silent River was written" in sent[0] and "born in Lisbon" in sent[0]
    assert c.confirm_chain(Q1, Q2, "Jane Holt", yes("the author"), "", BOOK, LIFE) == ""
    assert c.confirm_chain(Q1, Q2, "Jane Holt", lambda *a: c.Link(yes=False, quote="Jane Holt"), "", BOOK, LIFE) == ""


def piece(doc, answer):
    return {"doc": doc, "answer": answer, "query": f"q {answer}?", "span": {"text": f"text of {answer}"}}


def test_pieces_for_a_need_drop_repeats_and_need_two_files():
    a, b, d = piece("x", "A"), piece("x", "A again"), piece("y", "B")
    no_repeats = lambda *args: c.Repeats(numbers=[])
    assert c.pick_pieces("need", [a, b], no_repeats, "") == []                         # one file only
    assert c.pick_pieces("need", [a, b, d], lambda *args: c.Repeats(numbers=[2]), "") == [a, d]
    assert c.pick_pieces("need", [a, b, d], no_repeats, "") == [a, d, b]               # one per file first


def test_a_quote_counts_only_when_it_is_really_in_the_passage_and_more_than_a_word():
    assert c.quoted("born in   Lisbon and later", LIFE)
    assert not c.quoted("born in Paris", LIFE) and not c.quoted("Lisbon", LIFE)


def test_read_together_only_the_passages_this_person_would_use_are_kept():
    picked = [Q1, Q2]
    reply = lambda *kept: (lambda system, user, schema: c.Uses(kept=[c.Use(letter=l, quote=q) for l, q in kept]))
    assert c.one_task("her life", picked, [BOOK, LIFE], reply(("B", "born in Lisbon")), "") == [Q2]
    assert c.one_task("her life", picked, [BOOK, LIFE], reply(("a", "written by Jane Holt"), ("B", "born in Lisbon")), "") == picked
    assert c.one_task("her life", picked, [BOOK, LIFE], reply(("A", "born in Lisbon"), ("Z", "x y")), "") == []


def parts_mark(gives=("written by Jane Holt", "born in Lisbon"), verdict="TRUE", use="AB"):
    """A fake mark: each section gives its part if its quote is in it; the reader check returns verdict."""
    base = fake_mark(verdict)

    def ask(system, user, schema):
        if schema is c.Uses:
            return c.Uses(kept=[c.Use(letter=l, quote={"A": "written by Jane Holt", "B": "born in Lisbon"}[l]) for l in use])
        if schema is c.Repeats:
            return c.Repeats(numbers=[])
        quote = next((q for q in gives if q in user), "")
        return c.Part(yes=bool(quote), part=f"She is {quote}." if quote else "", quote=quote)
    return SimpleNamespace(ask=ask, READER_STANDARD="", span_at=base.span_at, reader_check=base.reader_check)


def test_a_planned_question_is_linked_when_each_section_proves_its_own_part_in_two_files():
    pool = SimpleNamespace(map=lambda f, xs: [f(x) for x in xs])
    plan = {"need": "What is known about the author of Silent River?", "persona": "Student", "contexts": [BOOK, LIFE]}
    links, why = c.spread_links([plan], SECS, CORPUS, parts_mark(), pool)
    assert why == ["linked"] and [p["span"]["text"] for p in links[0]["pieces"]] == ["written by Jane Holt", "born in Lisbon"]
    assert links[0]["pieces"][1]["answer"] == "She is born in Lisbon." and links[0]["pieces"][0]["doc"] == "books.txt"
    assert c.spread_links([plan], SECS, CORPUS, parts_mark(gives=("born in Lisbon",)), pool)[1][0].startswith("parts proven in fewer")
    assert c.spread_links([plan], SECS, CORPUS, parts_mark(verdict="NOT GIVEN"), pool)[1][0].startswith("parts proven in fewer")
    assert c.spread_links([plan], SECS, CORPUS, parts_mark(use="B"), pool)[1][0].startswith("parts proven in fewer")
    assert c.spread_links([plan], SECS, CORPUS, parts_mark(), pool, over=lambda: True)[1] == ["not checked: budget reached"]


def test_the_writer_sees_both_questions_of_a_chain_with_their_passages():
    import random
    who, length, text = c.compose_inputs({"kind": "chain", "persona": "Student", "words": "Jane Holt", "pieces": [Q1, Q2]}, random.Random(1))
    assert "Question 1: Who wrote" in text and "Question 2: Where was" in text and length in ("medium", "long")
    assert '"written by Jane Holt"' in text and '"born in Lisbon"' in text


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
             complete=lambda q, a, s, h, c: (s, False), missing_pieces=lambda q, s, h, secs, c, p: (s, 0), drop_unneeded=lambda q, s: s,
             jev_bands=lambda q, s: ([], []), ask=lambda *a, **k: None, READER_STANDARD="",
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
    assert checked("Where was the author of Silent River born?", full_mark(natural_pair=lambda q, h: False))[1].startswith("not really several")
    assert checked("Where was the author of Silent River born?", full_mark(real_chain=lambda q, h: False))[1].startswith("not a chain")
    assert checked("Where was the author of Silent River born?", full_mark(absent=lambda *a, **k: (False, "x")))[1].startswith("description fits")
    assert checked("Where was the author of Silent River born?", full_mark(spread_out=lambda r: False))[1] == "one file holds every piece"


def test_a_spread_question_skips_the_chain_checks():
    built, why = checked("What is known about the writer Jane Holt?", full_mark(real_chain=lambda q, h: False), kind="spread")
    assert why == "kept" and built["kind"] == "list"


def test_a_spread_question_gains_an_item_another_page_gives_and_is_dropped_when_too_scattered():
    more = {"doc": "people.txt", "start": LIFE.index("moved"), "end": LIFE.index("moved") + 15, "text": "moved to Paris"}
    grow = full_mark(missing_pieces=lambda q, s, h, secs, c, p: (s + [more], 1))
    built, why = checked("What is known about the writer Jane Holt?", grow, kind="spread")
    assert why == "kept" and [g["piece"] for g in built["gold"]] == [1, 2, 3] and "1 further items" in built["note"]
    chain, _ = checked("Where was the author of Silent River born?", grow)                     # chains are not searched for more
    assert [g["piece"] for g in chain["gold"]] == [1, 2]
    scattered = full_mark(missing_pieces=lambda q, s, h, secs, c, p: (None, 12))
    assert checked("What is known about her?", scattered, kind="spread")[1].startswith("too scattered")


def test_a_spread_question_one_page_answers_whole_is_rejected_but_not_one_with_some_of_the_items():
    both = {"doc": "x.txt", "start": 0, "end": 9, "text": "Jane Holt"}
    page = {"doc": "x.txt", "start": 0, "end": 40, "text": "Jane Holt wrote Silent River; born in Lisbon."}
    corpus = {**CORPUS, "x.txt": page["text"]}

    def mark(verdict):
        return full_mark(jev_bands=lambda q, s: ([page], []), ask=lambda system, user, schema: c.Link(yes=True, quote="Jane Holt wrote"),
                         span_at=lambda sec, quote, corp: both, reader_check=lambda q, a, s: (verdict if s == [both] else "TRUE", "q"))
    assert c.one_page_whole({"query": "q?"}, "a", [page], corpus, SimpleNamespace(map=lambda f, xs: [f(x) for x in xs]), mark("TRUE")) == both
    assert checked("What is known about her?", mark("TRUE"), kind="spread")[1] == "one page gives the whole answer: x.txt"
    assert checked("What is known about her?", mark("NOT GIVEN"), kind="spread")[1] == "kept"     # the page has only some items


def test_a_spread_key_drops_a_piece_the_question_does_not_need():
    drop = full_mark(drop_unneeded=lambda q, s: s[1:])
    built, why = checked("Where was she born?", drop, kind="spread")
    assert why == "pieces collapsed into one"


def test_a_planned_question_asked_again_in_other_words_is_kept_once():
    import numpy as np
    plans = [{"need": "What are my options for streaming data?"}, {"need": "What are the ways to stream data?"}, {"need": "How did the Alps form?"}]
    vecs = np.array([[1.0, 0.0], [0.9, 0.436], [0.0, 1.0]])
    asked = []

    def ask(system, user, schema):
        asked.append(user)
        return c.Link(yes="stream" in user.split("Question 2:")[1], quote="stream data")
    assert c.distinct(plans, vecs, ask, "") == [plans[0], plans[2]]
    assert len(asked) == 1                                                                    # only the close pair is judged
