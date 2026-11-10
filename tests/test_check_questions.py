# Tests for the checker's rules that aren't covered elsewhere: rule 8.3 (start and end of marked text) and the split rule;
# and check_rows, the same checks on any questions file (a user's own, through a config).
import json

from evaluation.check_questions import bad_ending, bad_start, check_rows, duplicate_ids, line_ending_problems
from evaluation.splits import assign_splits, fastapi_splits

TEXTS = {"a.md": "# Title\n\nThe answer is forty two.\n"}
GOOD = {"id": "q1", "question": "What is the answer?", "type": "lookup", "source": "hand-written", "split": "dev",
        "gold": [{"doc": "a.md", "start": 23, "end": 32}], "reference_answer": "forty two", "expected_answer": "42"}


def problems_of(*rows, prefix=None):
    lines = [r if isinstance(r, str) else json.dumps(r) for r in rows]
    return check_rows(lines, TEXTS, "q.jsonl", prefix)[1]


def test_check_rows_passes_a_row_whose_span_cuts_its_answer_exactly():
    assert TEXTS["a.md"][23:32] == "forty two"
    rows, problems = check_rows([json.dumps(GOOD), "", "  "], TEXTS, "q.jsonl")
    assert problems == [] and [r["id"] for r in rows] == ["q1"]                 # blank lines skipped


def test_check_rows_finds_a_span_one_character_off():
    msg, = problems_of({**GOOD, "gold": [{"doc": "a.md", "start": 23, "end": 33}]})
    assert msg.startswith("q.jsonl:1 q1: text[23:33] = 'forty two.'") and "expected 'forty two'" in msg


def test_check_rows_finds_an_unknown_document_and_a_span_past_the_end():
    assert "unknown doc b.md" in problems_of({**GOOD, "gold": [{"doc": "b.md", "start": 23, "end": 32}]})[0]
    assert "out of bounds" in problems_of({**GOOD, "gold": [{"doc": "a.md", "start": 30, "end": 99}]})[0]


def test_check_rows_reports_broken_rows_instead_of_crashing():
    found = problems_of("{not json", {"id": "q2"}, {**GOOD, "gold": "a.md 23-32"}, {**GOOD, "id": 7},
                        {**GOOD, "gold": [GOOD["gold"][0], {**GOOD["gold"][0], "start": 10, "end": 15, "text": "e ans"}],
                         "gold_mode": 3})
    assert "not valid JSON" in found[0] and "missing fields" in found[1] and "gold must be a list" in found[2]
    assert "id and question must be non-empty text" in found[3]
    assert "row could not be checked" in found[4] or "gold_mode" in found[4]


def test_check_rows_holds_ids_to_the_prefix_only_when_one_is_given():
    assert problems_of(GOOD) == []
    assert "id should start with fa-" in problems_of(GOOD, prefix="fa-")[0]


def test_duplicate_ids_and_windows_line_endings_are_found():
    assert duplicate_ids([GOOD, GOOD, {**GOOD, "id": "q2"}]) == ["duplicate id q1"]
    assert line_ending_problems({"a.md": "x\r\ny", "b.md": "x\ny"}, "docs") == ["docs/a.md: contains \\r"]


def test_marked_text_may_end_with_a_closing_mark_whose_opening_one_is_inside():
    assert not bad_ending("Step 1: import `FastAPI`")
    assert not bad_ending("1,232 kilometres (766 miles)")
    assert not bad_ending("about 200% to 300%")
    assert bad_ending("a sentence.") and bad_ending("dangling)") and bad_ending("space ")


def test_marked_text_may_start_with_markdown_or_code_marks_but_not_sentence_punctuation():
    for ok in ("### Path operations", "@app.get('/')", "$ uv add jinja2", "...and see how", "`Cookie`", "*bold*"):
        assert not bad_start(ok), ok
    for bad in (", and then", ". Next", ": the value", " leading space"):
        assert bad_start(bad), bad


def test_split_rule_is_seeded_and_adding_a_batch_moves_no_earlier_question():
    rows = [{"id": f"fa-{i:03d}", "source": "hand-written" if i <= 40 else "llm-written"} for i in range(1, 101)]
    first = fastapi_splits(rows)
    later = fastapi_splits(rows + [{"id": f"fa-{i:03d}", "source": "llm-written"} for i in range(101, 108)])
    assert all(later[r["id"]] == first[r["id"]] for r in rows)
    assert sum(v == "holdout" for v in first.values()) == 30                      # 30% of 40 + 30% of 60
    assert assign_splits([("a", "g"), ("b", "g")]) == assign_splits([("b", "g"), ("a", "g")])   # order doesn't matter
