# The final check on fake replies: no API call, no cost. Generic documents, not code names.
from types import SimpleNamespace

import pytest

pytest.importorskip("pydantic")

from evaluation.writer import final_check as f          # noqa: E402

LEAVE = "# Leave\n\n## Sick leave\n\nSick leave needs no manager approval."
ANNUAL = "# Leave\n\n## Annual leave\n\nAnnual leave needs a manager's approval."
OTHER = "# Pay\n\nSalaries are paid monthly."
CORPUS = {"sick.md": LEAVE, "annual.md": ANNUAL, "pay.md": OTHER}
SECS = [{"doc": d, "start": 0, "end": len(t), "text": t} for d, t in CORPUS.items()]


def place(doc, words, piece):
    at = CORPUS[doc].index(words)
    return {"doc": doc, "start": at, "end": at + len(words), "text": words, "piece": piece}


ROW = {"id": "qw-001", "question": "Do both sick and annual leave need a manager's approval?", "kind": "comparison", "persona": "Employee",
       "expected_answer": "Annual leave does; sick leave does not.",
       "gold": [place("sick.md", "Sick leave needs no manager approval.", 1), place("annual.md", "Annual leave needs a manager's approval.", 2)]}


def review(**over):
    base = dict(real_question=True, real_question_why="", one_page_answers_all=False, one_page_doc="", one_page_quote="", missing=[],
                unneeded=[], bad_copies=[], answer_supported=True, answer_why="", other_value=False, other_value_doc="",
                other_value_quote="")
    return f.Review(**{**base, **over})


def test_a_row_is_kept_only_when_every_review_question_passes():
    assert f.decide(review(), CORPUS) == (True, [], [])
    keep, failed, _ = f.decide(review(unneeded=[f.PieceIssue(piece=2, why="not asked")]), CORPUS)
    assert not keep and failed == ["unneeded piece 2: not asked"]
    keep, failed, _ = f.decide(review(real_question=False, real_question_why="two asks", answer_supported=False, answer_why="guess"), CORPUS)
    assert not keep and failed == ["not a real question: two asks", "answer not supported: guess"]


def test_a_finding_counts_only_when_its_quote_is_in_the_document_it_names():
    real = f.Missing(doc="pay.md", quote="Salaries are paid monthly.", why="pay is asked")
    made_up = f.Missing(doc="pay.md", quote="Bonuses are paid yearly.", why="bonus")
    keep, failed, aside = f.decide(review(missing=[real, made_up]), CORPUS)
    assert not keep and failed == ["missing: pay.md: pay is asked"] and aside == [("missing", "pay.md", "Bonuses are paid yearly.")]
    keep, failed, aside = f.decide(review(one_page_answers_all=True, one_page_doc="sick.md", one_page_quote="no such words here"), CORPUS)
    assert keep and aside == [("one page answers all", "sick.md", "no such words here")]


def test_another_value_for_the_point_that_the_question_does_not_rule_out_drops_the_row():
    keep, failed, _ = f.decide(review(other_value=True, other_value_doc="pay.md", other_value_quote="Salaries are paid monthly."), CORPUS)
    assert not keep and failed == ["another value for the point, not ruled out: pay.md"]


def test_a_finding_may_name_the_document_by_its_title_and_quote_several_paragraphs():
    corpus = {"Geological_history_of_Earth.txt": "Rodinia broke apart 750 Ma.\n\nOther text.\n\nThe Tethys Ocean was growing."}
    quote = "Rodinia broke apart 750 Ma.\n\nThe Tethys Ocean was growing."
    keep, failed, _ = f.decide(review(one_page_answers_all=True, one_page_doc="Geological history of Earth", one_page_quote=quote), corpus)
    assert not keep and failed == ["one page answers all: Geological history of Earth"]
    assert not f.found("Geological history of Earth", "Rodinia broke apart.\n\nThe Tethys Ocean was growing.", corpus)  # every part


def test_the_model_sees_each_place_with_its_document_headings_and_section_and_other_sections_apart():
    mark = SimpleNamespace(help_scores=lambda q, s: [0.1, 0.2, 0.9])
    key, others = f.material(ROW, SECS, CORPUS, mark)
    assert "Piece 1 | Document: sick | Headings: Leave > Sick leave" in key and "its section: # Leave" in key
    assert "[document pay.md]" in others and "[document sick.md]" not in others                 # the key's own sections are not repeated


def test_one_check_records_its_call_and_its_decision(tmp_path):
    path = f.trace.start(tmp_path, "test")
    reply = review(missing=[f.Missing(doc="pay.md", quote="Salaries are paid monthly.", why="pay")])
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=5)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        parse=lambda **k: SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=reply))], usage=usage))))
    res, _ = f.check(ROW, SECS, CORPUS, SimpleNamespace(help_scores=lambda q, s: [0.5] * len(s)), client)
    f.trace.stop()
    import json
    events = [json.loads(x)["event"] for x in open(path, encoding="utf-8")]
    assert not res["keep"] and res["failed"] == ["missing: pay.md: pay"] and events == ["final check material", "model", "final check"]
