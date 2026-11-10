# The marking path on fake model replies: no API call, no cost (Kanwal, 2026-11-01: check before paying). Needs the writer
# environment; skipped elsewhere.
import pytest

anthropic = pytest.importorskip("anthropic")
pytest.importorskip("typesafe_sdk")

from evaluation.writer import mark                     # noqa: E402
from evaluation.writer.recipes import RECIPES          # noqa: E402

DOC_A = "# Title\n\nYou set the code with `status_code=201` on the decorator, and the docs show it clearly for everyone."
DOC_B = "# Other\n\nThe response code can also change later through a temporary response object, as this page explains."
CORPUS = {"a.md": DOC_A, "b.md": DOC_B}
SECS = [{"doc": d, "start": 0, "end": len(t), "text": t} for d, t in CORPUS.items()]
BY_NAME = {r.name: r for r in RECIPES}


class Pool:
    map = staticmethod(lambda f, xs: [f(x) for x in xs])


def row(recipe, **over):
    base = {"recipe": recipe, "skip": False, "query": "How do I set the code on the decorator for my endpoint?",
            "answer": "Use status_code=201.", "quote": "`status_code=201`", "contexts": [DOC_A], "term": "status_code",
            "absent_part": "", "search_terms": [], "excluded": "", "trap_quote": "", "link_quotes": []}
    return {**base, **over}


@pytest.fixture
def judge(monkeypatch):
    """Every judgment says yes, with the given reply; a test changes what it needs."""
    replies = {"verdict": mark.Verdict(yes=True, quote="status_code=201"), "alone": False, "absent_ok": True, "real": True, "feeds": True, "compares": True, "items": True, "alone_ok": True, "outdated": False}

    def ask(system, user, schema, model=None, effort=None):
        if schema is mark.Solved:
            return mark.Solved(answer="Use it.", parts=["`status_code=201`"], missing="")
        if schema is mark.Answer:
            return mark.Answer(expected_answer="Set status_code=201 on the decorator.")
        if schema is mark.Reader:
            return mark.Reader(verdict="TRUE", reason="quote")
        if schema is mark.Copies:
            return mark.Copies(stated=[], other_answer=replies.get("other", ""))
        if schema is mark.Dropped:
            return mark.Dropped(numbers=[])
        if "alone answer the whole" in user:
            return mark.Verdict(yes=replies["alone"], quote="")
        if "Can a reader answer it from passage B" in user:
            return mark.Verdict(yes=False, quote="")
        if "really ask this" in user:
            return mark.Verdict(yes=replies["real"], quote="")
        if "set two things against each other" in user:
            return mark.Verdict(yes=replies["compares"], quote="")
        if "ask for several items" in user:
            return mark.Verdict(yes=replies["items"], quote="")
        if "describe the way in the marked part as deprecated" in user:
            return mark.Verdict(yes=replies["outdated"], quote="")
        if "complete and correct answer to the question" in user:
            return mark.Verdict(yes=True, quote="x")
        if "with nothing before it" in user:
            return mark.Verdict(yes=replies["alone_ok"], quote="")
        if "further item the question asks for" in user:
            return mark.Verdict(yes=bool(replies.get("further")), quote=replies.get("further", ""))
        if schema is mark.Wider:
            return mark.Wider(quote=replies.get("wider", ""))
        if schema is mark.Repeats:
            return mark.Repeats(numbers=[])
        if "specific result of the earlier step" in user:
            return mark.Verdict(yes=replies["feeds"], quote="")
        if "who read only this answer lack" in user:
            return mark.Verdict(yes=False, quote="")
        if "Quote the exact words if yes" in user:
            return mark.Verdict(yes=not replies["absent_ok"], quote="status_code=201")
        return replies["verdict"]
    monkeypatch.setattr(mark, "ask", ask)
    monkeypatch.setattr(mark, "jev_pages", lambda question, secs, skip=(): list(secs)[:2])
    monkeypatch.setattr(mark, "jev_bands", lambda question, secs: (list(secs)[:1], list(secs)[1:2]))
    monkeypatch.setattr(mark, "kind_of", lambda q: "how-to")
    return replies


def build(r):
    return mark.build_row(r, BY_NAME[r["recipe"]], SECS, CORPUS, Pool)


def test_a_plain_row_is_kept_with_exact_positions(judge):
    built, why = build(row("how-to"))
    assert why == "kept" and built["reference_answer"] == "`status_code=201`"
    assert DOC_A[built["gold"][0]["start"]:built["gold"][0]["end"]] == "`status_code=201`"


def test_false_premise_runs_with_no_search_terms_of_its_own(judge):
    built, why = build(row("false-premise", query="Why must the code go in the function body?", answer="It doesn't.",
                           absent_part="The code must go in the function body."))
    assert why == "kept" and built["type"] == "unanswerable" and built["gold"] == [] and built["evidence"]


def test_false_premise_without_a_stated_assumption_is_rejected(judge):
    assert build(row("false-premise"))[1] == "the wrong assumption isn't stated"


def test_unanswerable_is_rejected_when_a_section_answers_it(judge):
    judge["absent_ok"] = False
    r = row("unanswerable", search_terms=["limit"], answer="The documents don't cover this.")
    assert build(r)[1].startswith("proof of absence failed")


def test_partly_answerable_needs_absence_proved(judge):
    r = row("partly-answerable", absent_part="the maximum size", search_terms=["maximum"], answer="Use status_code=201. The documents don't cover the rest.")
    built, why = build(r)
    assert why == "kept" and "partly-answerable" in built["tags"] and "Not in the documents" in built["note"]


def test_exact_term_needs_the_name_in_the_answer_not_the_question(judge):
    assert build(row("exact term", query="What is the parameter called?", answer="status_code."))[1] == "kept"
    assert build(row("exact term", query="What does status_code do?", answer="status_code."))[1].startswith("exact term")


def test_silence_in_a_plain_answer_is_rejected(judge, monkeypatch):
    monkeypatch.setattr(mark, "expected", lambda r, s, how="": "The documents do not say.")
    assert build(row("how-to"))[1].startswith("says the documents are silent")


def test_an_exclusion_must_name_what_it_excludes_and_keep_its_trap_apart(judge):
    bad = row("exclusion-claim", query="Does the decorator set the code but not the body?", excluded="",
              trap_quote="the docs show it clearly for everyone")
    assert build(bad)[1] == "trap not shown"
    r = row("exclusion-list", query="Apart from the decorator, what else?", excluded="the decorator", trap_quote="`status_code=201`")
    assert build(r)[1] == "exclusion changes nothing"


def test_a_two_page_row_needs_quotes_from_both(judge, monkeypatch):
    monkeypatch.setattr(mark, "kind_of", lambda q: "comparison")
    r = row("comparison", contexts=[DOC_A, DOC_B], link_quotes=["status_code", "response code"], query="How do they differ?")
    assert build(r)[1] == "not really two pieces: quotes from one place"
    assert build({**r, "link_quotes": []})[1].startswith("not really two pieces: no shared subject")


def test_a_copy_holding_half_the_answer_is_dropped(judge, monkeypatch):
    half = {"doc": "b.md", "start": 0, "end": 20, "text": DOC_B[:20]}
    monkeypatch.setattr(mark, "reader_check", lambda q, a, spans: ("NOT GIVEN", "") if spans == [half] else ("TRUE", ""))
    assert mark.whole_copies({"query": "q"}, "a", [half], Pool) == []


def test_a_question_over_its_length_is_rejected_for_free(judge):
    assert build(row("how-to", length="short"))[1] == "longer than its length allows"
    assert build(row("how-to", length="long"))[1] == "kept"


def test_a_question_nobody_would_ask_is_rejected(judge):
    judge["real"] = False
    assert build(row("how-to"))[1] == "not a question a person would ask"


def test_a_chain_needs_one_steps_result_in_the_next(judge):
    judge["feeds"] = False
    assert mark.real_chain({"query": "q"}, SECS) is False
    judge["feeds"] = True
    assert mark.real_chain({"query": "q"}, SECS) is True


def test_a_list_keeps_its_kind_and_keywords_skip_the_kind_check(judge, monkeypatch):
    monkeypatch.setattr(mark, "kind_of", lambda q: "fact")
    assert build(row("list"))[0]["kind"] == "list"
    assert build(row("how-to"))[1].startswith("kind check")
    built, why = build(row("how-to", query="set status code decorator", style="Web search like queries"))
    assert why == "kept" and built["kind"] == "how-to"


def test_a_paraphrase_that_repeats_the_marked_text_is_rejected(judge, monkeypatch):
    monkeypatch.setattr(mark, "shared_words", lambda q, t: 0.9)
    assert build(row("paraphrase"))[1] == "paraphrase repeats the text"


def test_a_copy_must_give_the_same_fact_even_in_the_same_words(judge):
    piece = {"doc": "a.md", "start": 0, "text": "# Title"}
    elsewhere = {"doc": "b.md", "start": 0, "text": "# Title"}
    other = {"doc": "b.md", "start": 9, "text": "The response code"}
    assert mark.piece_copies({"query": "q"}, piece, [piece, elsewhere, other], Pool, SECS, "a") == [piece, elsewhere, other]
    judge["verdict"] = mark.Verdict(yes=False, quote="")
    assert mark.piece_copies({"query": "q"}, piece, [piece, elsewhere, other], Pool, SECS, "a") == [piece]


def test_a_comparison_must_compare(judge, monkeypatch):
    monkeypatch.setattr(mark, "kind_of", lambda q: "comparison")
    judge["compares"] = False
    r = row("comparison", contexts=[DOC_A, DOC_B], link_quotes=["status_code", "response code"], query="How do they differ?")
    assert build(r)[1] == "not a comparison: two topics side by side"


def test_a_yes_no_row_must_open_like_one_and_a_list_must_ask_for_items(judge):
    assert build(row("exclusion-claim", query="Which import style is right?"))[1] == "kind check: a yes/no question must open like one"
    judge["items"] = False
    built, why = build(row("list"))
    assert why == "kept" and built["kind"] == "how-to"


def test_a_part_that_leans_on_earlier_text_must_stand_alone(judge, monkeypatch):
    monkeypatch.setattr(mark, "solve", lambda r, used: mark.Solved(answer="a", parts=["The response code can also change later"], missing=""))
    judge["alone_ok"] = False
    r = row("how-to", contexts=[DOC_B])
    assert build(r)[0] is not None
    monkeypatch.setattr(mark, "solve", lambda r, used: mark.Solved(answer="a", parts=["This page explains"], missing=""))
    monkeypatch.setattr(mark, "span_at", lambda sec, q, corpus: {"doc": "b.md", "start": 0, "end": 18, "text": "This page explains"})
    assert build(r)[1] == "a marked part leans on the text before it"


def test_scattered_gathers_items_from_other_files_and_needs_two_files(judge, monkeypatch):
    monkeypatch.setattr(mark, "jev_bands", lambda q, s: (list(s), []))
    r = row("scattered", query="What are all the ways to set the code?")
    assert build(r)[1] == "not scattered: every item is in one file"
    judge["further"] = "The response code can also change later"
    built, why = build(r)
    assert why == "kept" and built["gold_mode"] == "all" and {g["doc"] for g in built["gold"]} == {"a.md", "b.md"}
    assert "further items found elsewhere" in built["note"]


def test_scattered_is_rejected_when_one_file_holds_every_piece_through_copies(judge, monkeypatch):
    doc_c = "# Third\n\n`status_code=201` and the response code can also change later through a temporary response object."
    corpus = {**CORPUS, "c.md": doc_c}
    secs = SECS + [{"doc": "c.md", "start": 0, "end": len(doc_c), "text": doc_c}]
    monkeypatch.setattr(mark, "jev_bands", lambda q, s: (list(s), []))
    judge["further"] = "The response code can also change later"
    monkeypatch.setattr(mark, "find_copies", lambda row, spans, used, s, c, pool, others=False: (
        [[{"doc": "c.md", "start": 0, "end": 17, "text": doc_c[:17]}], [{"doc": "c.md", "start": 22, "end": 61, "text": doc_c[22:61]}]], ""))
    r = row("scattered", query="What are all the ways to set the code?")
    assert mark.build_row(r, BY_NAME["scattered"], secs, corpus, Pool)[1] == "not scattered: one file holds every piece"


def test_an_exact_term_from_example_code_is_rejected(judge):
    doc = "# Code\n\nRun it like this:\n\n```python\nneedy_dependency = 1\n```\n\nThe status_code option sets the code."
    corpus = {"d.md": doc}
    secs = [{"doc": "d.md", "start": 0, "end": len(doc), "text": doc}]
    r = row("exact term", query="What is the dependency called?", answer="needy_dependency.", term="needy_dependency", contexts=[doc])
    assert mark.build_row(r, BY_NAME["exact term"], secs, corpus, Pool)[1] == "exact term: a name from example code"


def test_an_answer_the_documents_call_replaced_is_rejected(judge, monkeypatch):
    doc = "# Alternative ways (deprecated)\n\n## Setting it\n\nUse `status_code=201` on the decorator for every endpoint you have."
    corpus = {"o.md": doc}
    secs = [{"doc": "o.md", "start": 0, "end": len(doc), "text": doc}]
    judge["outdated"] = True
    r = row("how-to", contexts=[doc])
    assert mark.build_row(r, BY_NAME["how-to"], secs, corpus, Pool)[1] == "the answer is a way the documents say was replaced"


def test_another_right_answer_elsewhere_joins_a_one_place_key(judge):
    judge["other"] = "The response code can also change later"
    built, why = build(row("how-to"))
    assert why == "kept" and built["gold_mode"] == "any" and {g["doc"] for g in built["gold"]} == {"a.md", "b.md"}
    assert "other right answers" in built["note"]


def test_one_scan_per_question_is_reused(monkeypatch):
    calls = []

    async def fake(question, secs):
        calls.append(len(secs))
        return [0.5] * len(secs)
    monkeypatch.setattr(mark, "_help_scores", fake)
    mark.help_cache.clear()
    assert mark.help_scores("q", SECS) == [0.5, 0.5]
    assert mark.help_scores("q", SECS[1:]) == [0.5]
    assert calls == [2]


def test_a_copy_that_leans_back_must_stand_alone(judge):
    piece = {"doc": "a.md", "start": 0, "text": "# Title"}
    leaning = {"doc": "b.md", "start": 0, "text": "By doing that it works"}
    judge["alone_ok"] = False
    assert mark.piece_copies({"query": "q"}, piece, [leaning], Pool, SECS, "a") == []


def test_a_why_question_about_a_change_is_not_checked_for_old_ways(judge):
    doc = "# Changes\n\nBefore version 2, `status_code=201` was the way; it is deprecated now and replaced by another option."
    corpus = {"o.md": doc}
    secs = [{"doc": "o.md", "start": 0, "end": len(doc), "text": doc}]
    judge["outdated"] = True
    r = row("why", query="Why was the status code setting changed?", contexts=[doc])
    assert mark.build_row(r, BY_NAME["why"], secs, corpus, Pool)[1] != "the answer is a way the documents say was replaced"


def two_part(monkeypatch):
    monkeypatch.setattr(mark, "solve", lambda row, used: mark.Solved(
        answer="Both.", parts=["`status_code=201`", "a temporary response object"], missing=""))


def test_a_planned_spread_row_needs_pieces_from_two_files(judge, monkeypatch):
    two_part(monkeypatch)
    r = row("planned-spread", query="What are the ways to set the response code?", contexts=[DOC_A, DOC_B],
            link_quotes=["status_code=201", "response code"])
    built, why = build(r)
    assert why == "kept" and built["gold_mode"] == "all" and {g["doc"] for g in built["gold"]} == {"a.md", "b.md"}


def test_a_planned_chain_is_checked_as_a_chain(judge, monkeypatch):
    two_part(monkeypatch)
    judge["feeds"] = False
    r = row("planned-chain", query="Which object changes the code I set?", contexts=[DOC_A, DOC_B], link_quotes=["status_code=201", "response code"])
    assert build(r)[1] == "not a chain: the last step stands alone"
    judge["feeds"] = True
    assert build(r)[1] == "kept"


def test_a_blind_row_answered_from_one_file_is_rejected(judge, monkeypatch):
    r = row("blind", query="What are the ways to set the response code?", contexts=[DOC_A, DOC_B], link_quotes=["status_code=201", "response code"])
    assert build(r)[1] == "not really two pieces: quotes from one place"
