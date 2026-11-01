from evaluation.check_questions import KINDS, TAGS
from evaluation.writer.recipes import RECIPES
from evaluation.writer.spans import key_terms, locate, sections, trim


def test_sections_run_heading_to_heading_and_cover_the_whole_file():
    text = "# One\n\n" + "a" * 200 + "\n\n## Two\n\n" + "b" * 200 + "\n"
    two = text.index("## Two")
    heads = [{"type": "heading", "start": 0}, {"type": "heading", "start": two}]
    assert [(a, b) for _, a, b in sections("f.md", text, heads)] == [(0, two), (two, len(text))]


def test_a_short_section_joins_the_next_one():
    text = "# One\n\n## Two\n\n" + "b" * 200
    heads = [{"type": "heading", "start": 0}, {"type": "heading", "start": 7}]
    assert [(a, b) for _, a, b in sections("f.md", text, heads)] == [(0, len(text))]


def test_a_quote_is_found_exactly_or_rejected():
    text = "Use `status_code` here. Then more."
    assert locate("status_code", text) == (5, 16)
    assert locate("status code", text) is None                         # never repaired
    assert locate("Then", text, low=30) is None                        # only inside the section


def test_trim_applies_the_marked_text_rule():
    text = "  Use it here.  "
    start, end = trim(text, 0, len(text))
    assert text[start:end] == "Use it here"
    assert locate("(`x`)", "see (`x`) now") == (4, 9)                  # a closing mark with its opening one stays


def test_key_terms_keep_code_names_and_long_words():
    terms = key_terms("Set `status_code` on the decorator with HTTPException")
    assert "status_code" in terms and "decorator" in terms and "httpexception" in terms and "set" not in terms


def test_every_kind_and_trap_has_a_recipe():
    assert {r.kind for r in RECIPES} == KINDS
    assert {t for r in RECIPES for t in r.tags} == TAGS
    assert {r.outcome for r in RECIPES} == {"answer", "partly", "unanswerable", "false-premise"}
