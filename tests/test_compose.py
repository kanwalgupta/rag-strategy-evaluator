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


def test_pieces_for_a_need_drop_repeats_need_two_files_and_keep_every_part_of_a_chosen_section():
    a, b, d = piece("x", "A"), piece("x", "A again"), piece("y", "B")
    no_repeats = lambda *args: c.Repeats(numbers=[])
    assert c.pick_pieces("need", [a, b], no_repeats, "") == []                         # one file only
    assert c.pick_pieces("need", [a, b, d], lambda *args: c.Repeats(numbers=[2]), "") == [a, d]
    assert c.pick_pieces("need", [a, b, d], no_repeats, "") == [a, b, d]               # both parts of section x are kept
    many = [{**piece(f"f{i}", str(i)), "sec_start": 0} for i in range(6)]
    assert len(c.pick_pieces("need", many, no_repeats, "")) == c.MAX_PIECES            # at most MAX_PIECES sections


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
        if schema is c.Fuller:
            return None
        quote = next((q for q in gives if q in user), "")
        return c.Parts(parts=[c.Part(quote=quote, fact=f"She is {quote}.")] if quote else [])
    return SimpleNamespace(ask=ask, READER_STANDARD="", span_at=base.span_at, reader_check=base.reader_check)


TIPS = "# Tips\n\nUse a pen for forms. Use a pencil for drafts. See the Tools page for more. If unsure, use a pen."
TIPS_SEC = {"doc": "tips.txt", "start": 0, "end": len(TIPS), "text": TIPS}


def door_mark(parts, verdict=lambda fact: "TRUE", sent=None):
    """A fake mark for the one door: the section gives these (quote, fact) parts; the reader check judges each fact."""
    def ask(system, user, schema):
        if sent is not None:
            sent.append(user)
        if schema is c.Repeats:
            return c.Repeats(numbers=[])
        if schema is c.Fuller:
            return None
        return c.Parts(parts=[c.Part(quote=q, fact=f) for q, f in parts])
    return SimpleNamespace(ask=ask, READER_STANDARD="", span_at=fake_mark().span_at, MAX_EXTRA=9,
                           reader_check=lambda q, fact, spans: (verdict(fact), "q"), jev_bands=lambda q, s: ([], []))


def test_the_one_door_gives_every_part_of_a_section_and_proves_each():
    corpus = {"tips.txt": TIPS}
    parts = [("Use a pen for forms.", "Use a pen for forms."), ("If unsure, use a pen.", "When unsure, use a pen."),
             ("Use a pen for letters.", "Use a pen for letters."), ("Use a pencil for drafts.", "Pencils suit drafts.")]
    got = c.prove_section("What should I write with?", TIPS_SEC, corpus, door_mark(parts, lambda f: "NOT GIVEN" if "Pencils" in f else "TRUE"))
    assert [p["fact"] for p in got] == ["Use a pen for forms.", "When unsure, use a pen."]   # not in the file; not proven
    assert got[1]["span"]["text"] == "If unsure, use a pen." and got[1]["doc"] == "tips.txt"


def test_the_one_door_asks_only_for_further_parts_and_rejects_signposts_and_diagram_lines():
    sent = []
    c.prove_section("What should I write with?", TIPS_SEC, {"tips.txt": TIPS}, door_mark([], sent=sent), known=["Use a pen for forms."])
    assert "Facts already in the answer:\n1. Use a pen for forms." in sent[0] and "beyond the facts already in the answer" in sent[0]
    assert "only points to another page" in sent[0] and "not from diagram" in sent[0]


def test_a_judge_sees_the_document_and_headings_of_a_passage_but_the_key_does_not():
    guide = "# Staff guide\n\n## Leave\n\n### Sick leave\n\nEmployees may take 10 days."
    corpus = {"staff_guide.md": guide, "Fresno.txt": "There were 158,349 households."}
    at = guide.index("Employees")
    assert c.where("staff_guide.md", at, corpus) == "Document: staff guide | Headings: Staff guide > Leave > Sick leave"
    assert c.where("Fresno.txt", 0, corpus) == "Document: Fresno"                    # no headings: the file name is the title
    span = {"doc": "Fresno.txt", "start": 0, "end": 30, "text": "There were 158,349 households."}
    shown = c.labelled(span, corpus)
    assert shown["text"].startswith("[Document: Fresno]\n") and span["text"] == "There were 158,349 households."
    assert (shown["doc"], shown["start"], shown["end"]) == (span["doc"], span["start"], span["end"])
    sent = []
    c.prove_section("How large are households?", {**span, "end": 30}, corpus, door_mark([], sent=sent))
    assert "Passage (Document: Fresno)" in sent[0]


def test_a_quote_too_short_for_its_fact_is_asked_for_once_more_in_full_and_judged_again():
    corpus = {"tips.txt": TIPS}
    short = fake_mark().span_at(TIPS_SEC, "Use a pen for forms.", corpus)
    judged = []

    def mark(wider):
        def reader_check(q, fact, spans):
            judged.append(spans[0]["text"])
            return ("TRUE" if "pencil" in spans[0]["text"] else "NOT GIVEN", "q")
        return SimpleNamespace(READER_STANDARD="", span_at=fake_mark().span_at, reader_check=reader_check,
                               ask=lambda system, user, schema: c.Fuller(quote=wider))
    got = c.confirm("q", "A pen for forms, a pencil for drafts.", short, TIPS_SEC, corpus, mark("Use a pen for forms. Use a pencil for drafts."))
    assert got["text"] == "Use a pen for forms. Use a pencil for drafts." and len(judged) == 2
    assert c.confirm("q", "x", short, TIPS_SEC, corpus, mark("Use a pencil for drafts.")) is None      # must contain the first quote
    assert c.confirm("q", "x", short, TIPS_SEC, corpus, mark("")) is None


def test_the_key_grows_from_the_pieces_own_sections_even_when_the_scan_sends_none():
    piece_ = {"fact": "Use a pen for forms.", "span": {"doc": "tips.txt", "start": 0, "end": 20, "text": "Use a pen for forms."}}
    mark = door_mark([("Use a pen for forms.", "Use a pen for forms."), ("If unsure, use a pen.", "When unsure, use a pen.")])
    pool = SimpleNamespace(map=lambda f, xs: [f(x) for x in xs])
    pieces, added = c.grow_key({"query": "What should I write with?"}, [piece_], [TIPS_SEC], [TIPS_SEC], {"tips.txt": TIPS}, pool, mark)
    assert added == 1 and [p["fact"] for p in pieces] == ["Use a pen for forms.", "When unsure, use a pen."]
    mark.MAX_EXTRA = 0
    assert c.grow_key({"query": "q"}, [piece_], [TIPS_SEC], [TIPS_SEC], {"tips.txt": TIPS}, pool, mark) == (None, 1)


def test_a_new_fact_that_repeats_one_already_in_the_key_is_not_added_twice():
    piece_ = {"fact": "Use a pen for forms.", "span": {"doc": "tips.txt", "start": 0, "end": 20, "text": "Use a pen for forms."}}
    mark = door_mark([("If unsure, use a pen.", "When unsure, use a pen.")])
    mark.ask = lambda system, user, schema: c.Repeats(numbers=[2]) if schema is c.Repeats else c.Parts(
        parts=[c.Part(quote="If unsure, use a pen.", fact="When unsure, use a pen.")])
    pool = SimpleNamespace(map=lambda f, xs: [f(x) for x in xs])
    assert c.grow_key({"query": "q"}, [piece_], [TIPS_SEC], [TIPS_SEC], {"tips.txt": TIPS}, pool, mark) == ([piece_], 0)


OTHER = "# Forms\n\nForms need a pen. Pencils suit drafts."
OTHER_SEC = {"doc": "other.txt", "start": 0, "end": len(OTHER), "text": OTHER}


def test_read_once_matches_each_sections_facts_to_the_pieces_without_reading_again():
    piece_ = {"fact": "Use a pen for forms.", "span": {"doc": "tips.txt", "start": 9, "end": 29, "text": "Use a pen for forms."}}
    stated = {"tips.txt": [("Use a pen for forms.", "Use a pen for forms."), ("If unsure, use a pen.", "When unsure, use a pen.")],
              "other.txt": [("Forms need a pen.", "Forms need a pen."), ("Pencils suit drafts.", "Pencils suit drafts.")]}
    calls = []

    def ask(system, user, schema):
        calls.append(schema)
        if schema is c.Fuller:
            return None
        if schema is c.Sames:                     # 2 and 4 are piece 1 again; 3 and 5 are new
            return c.Sames(pairs=[c.Same(number=2, same_as=1), c.Same(number=3, same_as=3), c.Same(number=4, same_as=1),
                                  c.Same(number=5, same_as=5)])
        doc = "tips.txt" if "Tips" in user else "other.txt"
        return c.Parts(parts=[c.Part(quote=q, fact=f) for q, f in stated[doc]])
    mark = SimpleNamespace(ask=ask, READER_STANDARD="", span_at=fake_mark().span_at, MAX_EXTRA=9, jev_bands=lambda q, s: ([OTHER_SEC], []),
                           reader_check=lambda q, fact, spans: ("NOT GIVEN" if "Pencils" in fact else "TRUE", "q"))
    pool = SimpleNamespace(map=lambda f, xs: [f(x) for x in xs])
    pieces, added, cover, note = c.read_once({"query": "What should I write with?"}, [piece_], [TIPS_SEC], [TIPS_SEC, OTHER_SEC],
                                             {"tips.txt": TIPS, "other.txt": OTHER}, pool, mark)
    assert added == 1 and [p["fact"] for p in pieces] == ["Use a pen for forms.", "When unsure, use a pen."]   # the pencil fact failed
    assert [s["text"] for s in pieces[0]["places"]] == ["Forms need a pen."] and pieces[1]["places"] == []
    assert cover == {("tips.txt", 0): {0, 1}, ("other.txt", 0): {0}}
    assert calls.count(c.Parts) == 2 and calls.count(c.Sames) == 1                             # each section read once
    assert "2 sections, 4 facts" in note


def test_with_read_once_places_come_from_the_reading_and_a_page_giving_every_piece_is_rejected(monkeypatch):
    place = {"doc": "people.txt", "start": LIFE.index("moved"), "end": LIFE.index("moved") + 14, "text": "moved to Paris"}

    def fake(cover):
        return lambda q, pieces, home, secs, corpus, pool, mark: (
            [{**pieces[0], "places": [place]}, {**pieces[1], "places": []}], 0, cover, "read once")
    monkeypatch.setattr(c, "READ_ONCE", True)
    monkeypatch.setattr(c, "read_once", fake({("books.txt", 0): {0}, ("people.txt", 0): {1}}))
    built, why = checked("What is known about the writer Jane Holt?", full_mark(find_copies=None), kind="spread")
    assert why == "kept" and ("people.txt", "moved to Paris", 1) in [(g["doc"], g["text"], g["piece"]) for g in built["gold"]]
    monkeypatch.setattr(c, "read_once", fake({("books.txt", 0): {0, 1}}))
    assert checked("What is known about her?", full_mark(), kind="spread")[1] == "one page gives the whole answer: books.txt"
    page_1 = lambda s: [(x["doc"], x["start"], x["end"]) for x in s] == [(SECS[0]["doc"], 0, SECS[0]["end"])]
    assert checked("What is known about her?", full_mark(reader_check=lambda q, a, s: ("NOT GIVEN", "") if page_1(s) else ("TRUE", "")),
                   kind="spread")[1] == "kept"                                                # the reader must confirm the page


def test_copies_are_asked_for_the_fact_not_the_wording_of_the_page_it_came_from(monkeypatch):
    mark = pytest.importorskip("evaluation.writer.mark")
    sent = []
    monkeypatch.setattr(mark, "jev_bands", lambda q, s: ([], list(s)))
    monkeypatch.setattr(mark, "ask", lambda system, user, schema, model=None: sent.append(user) or mark.Copies(stated=[]))
    pool = SimpleNamespace(map=lambda f, xs: [f(x) for x in xs])
    span = {"doc": "tips.txt", "start": 0, "end": 20, "text": "see the defined cookies in the docs UI at /docs"}
    mark.find_copies({"query": "Where are the docs?"}, [span], [], [TIPS_SEC], {"tips.txt": TIPS}, pool, facts=["The docs UI is at /docs."])
    assert "1. The docs UI is at /docs." in sent[0] and "cookies" not in sent[0]
    mark.find_copies({"query": "Where are the docs?"}, [span], [], [TIPS_SEC], {"tips.txt": TIPS}, pool)
    assert "cookies" in sent[1]                                                               # the normal build is unchanged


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
    pytest.importorskip("ragas")                                      # compose_inputs reads the personas from generate.py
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
             find_copies=lambda q, spans, home, secs, corpus, pool, facts=None: ([[] for _ in spans], "note"),
             piece_copies=lambda q, s, cps, pool, secs, a, fact=None: cps, dedupe=lambda g: g, drop_unneeded=lambda q, s: s,
             jev_bands=lambda q, s: ([], []), ask=lambda *a, **k: None, READER_STANDARD="", MAX_EXTRA=9, MAX_COPIES=15, help_scores=lambda q, s: [0.0] * len(s),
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


def test_a_spread_question_gains_an_item_another_page_gives_and_is_dropped_when_too_scattered(monkeypatch):
    more = {"fact": "She moved to Paris.", "span": {"doc": "people.txt", "start": LIFE.index("moved"), "end": LIFE.index("moved") + 14,
                                                    "text": "moved to Paris"}}
    monkeypatch.setattr(c, "grow_key", lambda q, pieces, home, secs, corpus, pool, mark: (pieces + [more], 1))
    copies_asked = []
    mark = full_mark(find_copies=lambda q, spans, home, secs, corpus, pool, facts=None: copies_asked.append(facts) or ([[] for _ in spans], "n"))
    built, why = checked("What is known about the writer Jane Holt?", mark, kind="spread")
    assert why == "kept" and [g["piece"] for g in built["gold"]] == [1, 2, 3] and "1 further items" in built["note"]
    assert copies_asked[0] == ["Jane Holt.", "Lisbon.", "She moved to Paris."]                 # copies are asked for the facts
    chain, _ = checked("Where was the author of Silent River born?", mark)                     # chains are not searched for more
    assert [g["piece"] for g in chain["gold"]] == [1, 2] and copies_asked[1] is None
    monkeypatch.setattr(c, "grow_key", lambda *a: (None, 12))
    assert checked("What is known about her?", full_mark(), kind="spread")[1].startswith("too scattered")


def test_a_comparison_keeps_its_two_facts_as_a_closed_key_and_must_really_compare(monkeypatch):
    monkeypatch.setattr(c, "grow_key", lambda *a: pytest.fail("a comparison's key is closed: nothing is searched for"))
    built, why = checked("Were Silent River and its author both from Lisbon?", full_mark(real_comparison=lambda q, h: True), kind="comparison")
    assert why == "kept" and built["kind"] == "comparison" and [g["piece"] for g in built["gold"]] == [1, 2]
    assert checked("Were they both from Lisbon?", full_mark(real_comparison=lambda q, h: False), kind="comparison")[1].startswith("not a comparison")


CITY_A = "# Avon\n\nThe average household size was 2.9."
CITY_B = "# Bray\n\nThe average household size was 2.1. In 2000 the average household size was 2.4."
CITY_C = "# Guide\n\nAvon households hold 2.9 people on average."
CITIES = {"avon.txt": CITY_A, "bray.txt": CITY_B, "guide.txt": CITY_C}
CITY_SECS = [{"doc": d, "start": 0, "end": len(t), "text": t} for d, t in CITIES.items()]


def city_piece(doc, words, fact):
    at = CITIES[doc].index(words)
    return {"fact": fact, "span": {"doc": doc, "start": at, "end": at + len(words), "text": words}}


def test_places_are_searched_per_fact_and_another_value_for_the_point_is_noticed():
    scored = []

    def ask(system, user, schema):
        if "Avon households hold" in user and "Avon's average" in user:
            return c.Seen(states=True, quote="Avon households hold 2.9 people on average.", other=False, other_quote="")
        if "In 2000" in user and "Bray's average" in user:
            return c.Seen(states=True, quote="The average household size was 2.1.", other=True, other_quote="In 2000 the average household size was 2.4.")
        return c.Seen(states=False, quote="", other=False, other_quote="")

    def help_scores(text, secs):
        scored.append(text)
        return [1.0 if text.startswith("Avon") == (s["doc"] != "bray.txt") else 0.0 for s in secs]
    mark = SimpleNamespace(ask=ask, READER_STANDARD="", span_at=fake_mark().span_at, MAX_COPIES=15, help_scores=help_scores)
    pieces = [city_piece("avon.txt", "The average household size was 2.9.", "Avon's average household size is 2.9."),
              city_piece("bray.txt", "The average household size was 2.1.", "Bray's average household size is 2.1.")]
    copies, others = c.fact_copies({"query": "Which has larger households, Avon or Bray?"}, pieces, CITY_SECS, CITIES,
                                   SimpleNamespace(map=lambda f, xs: [f(x) for x in xs]), mark)
    assert scored == [p["fact"] for p in pieces]                                   # each fact gets its own search
    assert [s["doc"] for s in copies[0]] == ["guide.txt"] and copies[1] == []      # the piece's own words are not its copy
    assert [s["text"] for s in others[1]] == ["In 2000 the average household size was 2.4."]


def test_another_value_for_the_point_needs_the_question_to_name_its_scope():
    other = [{"doc": "bray.txt", "text": "In 2000 the average household size was 2.4."}]
    no = SimpleNamespace(READER_STANDARD="", ask=lambda system, user, schema: c.Link(yes=False, quote=""))
    assert c.scoped({"query": "q"}, "fact", [], no)
    assert not c.scoped({"query": "Which has larger households?"}, "fact", other, no)


def test_a_long_span_is_cut_to_the_fewest_sentences_that_still_prove_its_fact():
    text = ("There were 46,917 households, of which 16.7% had children. " * 3) + "The average household size was 1.87."
    corpus = {"town.txt": "# Town\n\n" + text}
    at = corpus["town.txt"].index("There")
    span = {"doc": "town.txt", "start": at, "end": at + len(text), "text": text}
    mark = SimpleNamespace(reader_check=lambda q, fact, s: ("TRUE" if "1.87" in s[0]["text"] else "NOT GIVEN", ""))
    cut = c.trim(span, "The town's average household size is 1.87.", "q", corpus, mark)
    assert cut["text"] == "The average household size was 1.87." and corpus["town.txt"][cut["start"]:cut["end"]] == cut["text"]
    short = {**span, "text": "Short.", "end": at + 6}
    assert c.trim(short, "f", "q", corpus, mark) is short


def test_variety_keeps_one_row_per_pair_of_documents_and_a_few_per_document(monkeypatch):
    monkeypatch.setattr(c, "MAX_PER_DOC", 2)
    row = lambda a, b, q: {"kind": "comparison", "question": q, "gold": [{"doc": a, "piece": 1}, {"doc": b, "piece": 2}]}
    rows = [row("x", "y", "1"), row("y", "x", "2"), row("x", "z", "3"), row("x", "w", "4"), {"kind": "list", "question": "5", "gold": []}]
    kept, dropped = c.variety(rows)
    assert [r["question"] for r in kept] == ["1", "3", "5"]
    assert [why.split(":")[0] for _, why in dropped] == ["variety", "variety"] and "same two documents" in dropped[0][1]


def test_a_comparison_searches_places_per_fact_and_needs_a_scope_when_values_differ(monkeypatch):
    other = {"doc": "people.txt", "start": 0, "end": 4, "text": "# Pe"}
    monkeypatch.setattr(c, "fact_copies", lambda q, pieces, secs, corpus, pool, mark: ([[] for _ in pieces], [[], [other]]))
    mark = full_mark(real_comparison=lambda q, h: True, find_copies=None, ask=lambda *a, **k: c.Link(yes=False, quote=""))
    assert checked("Were they both from Lisbon?", mark, kind="comparison")[1] == "no scope: another value for the point in people.txt"
    monkeypatch.setattr(c, "fact_copies", lambda q, pieces, secs, corpus, pool, mark: ([[] for _ in pieces], [[], []]))
    assert checked("Were they both from Lisbon?", full_mark(real_comparison=lambda q, h: True, find_copies=None), kind="comparison")[1] == "kept"


def test_a_spread_question_one_page_answers_whole_is_rejected_but_not_one_with_some_of_the_items():
    both = {"doc": "x.txt", "start": 0, "end": 9, "text": "Jane Holt"}
    page = {"doc": "x.txt", "start": 0, "end": 40, "text": "Jane Holt wrote Silent River; born in Lisbon."}
    corpus = {**CORPUS, "x.txt": page["text"]}

    def mark(verdict):
        return full_mark(jev_bands=lambda q, s: ([page], []),
                         ask=lambda system, user, schema: c.Link(yes=True, quote="Jane Holt wrote") if schema is c.Link else None,
                         span_at=lambda sec, quote, corp: both,
                         reader_check=lambda q, a, s: (verdict if [(x["doc"], x["start"]) for x in s] == [("x.txt", 0)] else "TRUE", "q"))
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


# ---------- confirmation questions: the key checks (DECISIONS 2026-11-09) ----------

AUTH = "# Auth\n\nHTTPBasic gives you an object with the username and the password."
TOKEN = "# Tokens\n\nOAuth2PasswordBearer gives you the token as a str. It never gives a username."
AUTH_CORPUS = {"auth.txt": AUTH, "token.txt": TOKEN}
CLAIM = "Does HTTPBasic give me a username/password object, while OAuth2PasswordBearer gives me a username too?"


def auth_span(doc, words, piece):
    at = AUTH_CORPUS[doc].index(words)
    return {"doc": doc, "start": at, "end": at + len(words), "text": words, "piece": piece}


def claim_row(answer, gold=None):
    gold = gold if gold is not None else [auth_span("auth.txt", "HTTPBasic gives you an object with the username and the password.", 1),
                                          auth_span("token.txt", "OAuth2PasswordBearer gives you the token as a str.", 2),
                                          auth_span("token.txt", "It never gives a username.", 2)]
    return {"question": CLAIM, "gold_mode": "all", "gold": gold, "expected_answer": answer, "tags": [], "note": ""}


def claim_mark(replies):
    """A fake mark whose Sonnet answers the contradiction question per span: replies maps words in the span to (contradicts,
    quote); a span not listed is silent on the claim."""
    sent = []

    def ask(system, user, schema):
        assert schema is c.Contradiction
        sent.append(user)
        span = user.split("]\n", 1)[1].split("\n\nDoes this quoted passage", 1)[0]
        hit = next((v for k, v in replies.items() if k in span), (False, ""))
        return c.Contradiction(contradicts=hit[0], quote=hit[1])
    return SimpleNamespace(ask=ask, READER_STANDARD="", sent=sent)


def test_a_yes_with_a_proven_piece_for_each_half_passes_without_a_model_call():
    mark = claim_mark({})
    assert c.confirmation_key(claim_row("Yes. HTTPBasic gives both, and the bearer gives a str."), AUTH_CORPUS, mark) == \
        (True, "Confirmation question: Yes.")
    assert mark.sent == []


def test_a_half_of_the_claim_without_its_own_proven_piece_is_rejected():
    one = [auth_span("auth.txt", "HTTPBasic gives you an object with the username and the password.", 1)]
    why = "confirmation: a half of the claim has no proven piece"
    assert c.confirmation_key(claim_row("Yes.", one), AUTH_CORPUS, claim_mark({})) == (False, why)
    not_all = {**claim_row("Yes."), "gold_mode": "any"}
    assert c.confirmation_key(not_all, AUTH_CORPUS, claim_mark({})) == (False, why)
    moved = claim_row("Yes.")                                                  # piece 1's text is not the file's text there
    moved["gold"][0] = {**moved["gold"][0], "start": moved["gold"][0]["start"] + 1, "end": moved["gold"][0]["end"] + 1}
    assert c.confirmation_key(moved, AUTH_CORPUS, claim_mark({})) == (False, why)


@pytest.mark.parametrize("answer", ["Maybe.", "Partly: HTTPBasic does.", "Not quite.", "Nobody says.", "", "It does. Yes."])
def test_an_answer_that_does_not_open_with_yes_or_no_is_rejected(answer):
    assert c.confirmation_key(claim_row(answer), AUTH_CORPUS, claim_mark({})) == (False, "confirmation: answer is not a yes or no")


def test_a_no_needs_a_quote_that_contradicts_the_claim():
    contradicting = claim_mark({"It never gives a username.": (True, "It never gives a username.")})
    ok, note = c.confirmation_key(claim_row("  No. The bearer gives only a str."), AUTH_CORPUS, contradicting)
    assert ok and note == "Confirmation question: No, contradicted by piece 2: 'It never gives a username.'."
    assert "contradict the claim '" + CLAIM + "'" in contradicting.sent[0]
    assert "[Document: auth" in contradicting.sent[0] and "]\nHTTPBasic gives you an object" in contradicting.sent[0]   # and where
    assert len(contradicting.sent) == 3                                        # every span in key order, until one contradicts


def test_a_no_with_only_silent_quotes_is_rejected():
    why = "confirmation: a No without a quote that contradicts the claim"
    assert c.confirmation_key(claim_row("No."), AUTH_CORPUS, claim_mark({})) == (False, why)
    says_no_quote = claim_mark({"token as a str": (True, "")})                 # yes, but no words to show for it
    assert c.confirmation_key(claim_row("No."), AUTH_CORPUS, says_no_quote) == (False, why)
    quotes_but_says_no = claim_mark({"token as a str": (False, "gives you the token as a str")})   # a real quote, no contradiction
    assert c.confirmation_key(claim_row("No."), AUTH_CORPUS, quotes_but_says_no) == (False, why)


def test_a_returned_quote_that_is_not_in_the_span_is_not_accepted():
    why = "confirmation: a No without a quote that contradicts the claim"
    invented = claim_mark({"token as a str": (True, "It only gives a token, never a username.")})
    assert c.confirmation_key(claim_row("No."), AUTH_CORPUS, invented) == (False, why)
    from_the_label = claim_mark({"token as a str": (True, "Document: token")})  # words of the heading line, not of the span
    assert c.confirmation_key(claim_row("No."), AUTH_CORPUS, from_the_label) == (False, why)
