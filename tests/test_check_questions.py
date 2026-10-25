# Tests for the checker's rules that aren't covered elsewhere: rule 8.3 (start and end of marked text) and the split rule.
from evaluation.check_questions import bad_ending, bad_start
from evaluation.splits import assign_splits, fastapi_splits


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
