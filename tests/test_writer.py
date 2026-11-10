from evaluation.check_questions import KINDS, TAGS
from evaluation.writer.recipes import RECIPES
from evaluation.writer.spans import clean_span, exact_copies, key_terms, locate, says_silent, sections, trim, writer_voice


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


def test_silence_claims_and_writer_voice_are_caught():
    assert says_silent("The docs do not say how") and says_silent("Nothing more is said about it")
    assert says_silent("This is not mentioned") and not says_silent("Do not use it here")
    assert writer_voice("The text shows this") and writer_voice("According to the passage, yes")
    assert not writer_voice("Add status_code to the decorator")


def test_clean_span_drops_bullets_and_fences_from_the_edges():
    text = "* **Swagger UI**: at `/docs`"
    assert text[slice(*clean_span(text, 0, len(text)))] == "**Swagger UI**: at `/docs`"
    code = "```python\nx = 1\n```"
    assert code[slice(*clean_span(code, 0, len(code)))] == "x = 1"


def test_exact_copies_finds_every_place():
    got = exact_copies("uv add x", {"a.md": "uv add x and uv add x", "b.md": "no", "c.md": "run uv add x"})
    assert [(g["doc"], g["start"]) for g in got] == [("a.md", 0), ("a.md", 13), ("c.md", 4)]


def test_every_kind_and_trap_has_a_recipe():
    assert {r.kind for r in RECIPES} == KINDS
    assert {t for r in RECIPES for t in r.tags} == TAGS - {"confirmation"}   # set by the comparison checks, not asked for by a recipe
    assert {r.outcome for r in RECIPES} == {"answer", "partly", "unanswerable", "false-premise"}


def test_persona_shares_add_up_and_split_evenly():
    from evaluation.writer.settings import persona_weights
    w = persona_weights()
    assert abs(sum(w.values()) - 1) < 1e-9 and w["New developer"] == 0.3 and w["Tech lead"] == 0.3 and w["Manager"] == 0.05


def test_length_shares_add_up_and_a_paraphrase_is_measured():
    from evaluation.writer.settings import LENGTHS
    from evaluation.writer.spans import shared_words, writer_voice
    assert abs(sum(share for share, _ in LENGTHS.values()) - 1) < 1e-9
    assert shared_words("uses async await here", "If your code uses async") == 0.5
    assert writer_voice("The facts describe it.")


def test_spread_out_and_leaning_text_are_plain_python():
    from evaluation.writer.spans import leans_back, spread_out
    near = {"gold_mode": "all", "gold": [{"doc": "a", "piece": 1}, {"doc": "a", "piece": 2}]}
    far = {"gold_mode": "all", "gold": [{"doc": "a", "piece": 1}, {"doc": "b", "piece": 2}]}
    assert not spread_out(near) and spread_out(far)
    assert leans_back("This means the code") and not leans_back("Use this code")


def test_the_mix_still_adds_up_to_105_with_scattered():
    from evaluation.writer.recipes import MIX, RECIPES
    assert sum(MIX.values()) == 105 and MIX["scattered"] == 8 and set(MIX) == {r.name for r in RECIPES}


def test_a_name_counts_as_prose_only_outside_fenced_code():
    from evaluation.writer.spans import in_prose
    text = "Use `status_code` here.\n\n```python\nneedy_dependency = 1\n```"
    assert in_prose("status_code", text) and not in_prose("needy_dependency", text)


def test_the_headings_above_a_section_are_known():
    from evaluation.writer.spans import heading_trail
    text = "# Events\n\n## Alternative Events (deprecated)\n\n### shutdown event\n\ncode\n\n## Other\n\nx"
    assert heading_trail(text, text.index("code")) == "Events > Alternative Events (deprecated) > shutdown event"
    assert heading_trail(text, text.index("x")) == "Events > Other"
