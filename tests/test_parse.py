# Tests for the parsers: every element's text is an exact slice, and each Markdown block gets the right type.
from pathlib import Path

from evaluation.parse import parse, parse_markdown, parse_text

PAGE = """## Optional parameters

You can declare optional parameters, by setting their default to None:

```python
async def read_item(q: str | None = None):

    return q
```

Here, q is optional.

/// tip

A box can hold code:

```python
x = 1
```

///

- GET
- POST

  more about POST

| a | b |
|---|---|

Last line."""


def kinds(text):
    return [(e["type"], text[e["start"]:e["end"]].splitlines()[0]) for e in parse_markdown(text)]


def test_each_markdown_block_gets_its_type():
    assert [k for k, _ in kinds(PAGE)] == ["heading", "paragraph", "code", "paragraph", "box", "list", "table", "paragraph"]


def test_code_with_blank_lines_inside_stays_one_element():
    code = [e for e in parse_markdown(PAGE) if e["type"] == "code"][0]
    assert PAGE[code["start"]:code["end"]].endswith("    return q\n```")


def test_a_box_holding_code_is_one_box():
    box = [e for e in parse_markdown(PAGE) if e["type"] == "box"][0]
    text = PAGE[box["start"]:box["end"]]
    assert text.startswith("/// tip") and text.endswith("///") and "x = 1" in text


def test_a_list_continues_across_a_blank_line_when_indented():
    lst = [e for e in parse_markdown(PAGE) if e["type"] == "list"][0]
    assert PAGE[lst["start"]:lst["end"]].endswith("more about POST")


def test_elements_cover_every_non_blank_character_once():
    covered = [0] * len(PAGE)
    for e in parse_markdown(PAGE):
        for p in range(e["start"], e["end"]):
            covered[p] += 1
    assert all(c <= 1 for c in covered)                                     # no overlap
    assert all(covered[p] for p, ch in enumerate(PAGE) if not ch.isspace())  # nothing left out


def test_plain_text_is_paragraphs_split_at_blank_lines():
    text = "First paragraph.\nStill first.\n\nSecond paragraph."
    assert [text[e["start"]:e["end"]] for e in parse_text(text)] == ["First paragraph.\nStill first.", "Second paragraph."]


def test_parser_is_chosen_by_extension():
    assert parse("a.md", "# Title")[0]["type"] == "heading"
    assert parse("a.txt", "# Title")[0]["type"] == "paragraph"


def test_real_corpora_every_element_is_an_exact_slice_and_nothing_is_left_out():
    root = Path(__file__).resolve().parent.parent / "evaluation"
    for path in list((root / "fastapi" / "docs").glob("*.md")) + list((root / "squad" / "docs").glob("*.txt")):
        text = open(path, encoding="utf-8", newline="").read()
        elements = parse(path.name, text)
        last = 0
        for e in elements:
            assert last <= e["start"] < e["end"] <= len(text), (path.name, e)
            assert text[last:e["start"]].strip() == "", (path.name, e)       # only blank space between elements
            last = e["end"]
        assert text[last:].strip() == "", path.name


def test_a_box_end_marker_inside_code_does_not_end_the_box():
    text = "/// note\n\n```text\n///\n```\n\nStill in the box.\n\n///\n\nAfter."
    els = parse_markdown(text)
    assert [e["type"] for e in els] == ["box", "paragraph"]
    assert text[els[0]["start"]:els[0]["end"]].endswith("Still in the box.\n\n///")


def test_numbered_lists_are_lists():
    text = "Steps:\n\n1. Install\n2. Run\n3) Test"
    assert [e["type"] for e in parse_markdown(text)] == ["paragraph", "list"]


# --- generic Markdown cases found by the 2026-10-24 review (none occur in the FastAPI pages) -------------------------
def test_tilde_fences_and_longer_fences_are_code():
    tilde = '~~~python' + chr(10) + 'x = 1' + chr(10) + '~~~'
    assert [e['type'] for e in parse_markdown(tilde)] == ['code']
    four = '````md' + chr(10) + '```python' + chr(10) + 'x = 1' + chr(10) + '```' + chr(10) + '````' + chr(10) + chr(10) + 'After.'
    els = parse_markdown(four)
    assert [e['type'] for e in els] == ['code', 'paragraph']                 # the inner ``` doesn't close the outer ````


def test_a_fence_with_a_language_inside_code_opens_nothing_and_closes_nothing():
    text = '```jinja' + chr(10) + '```html' + chr(10) + '<p>x</p>' + chr(10) + '```' + chr(10) + chr(10) + 'After.'
    assert [e['type'] for e in parse_markdown(text)] == ['code', 'paragraph']


def test_hashtags_and_indented_hash_lines_are_not_headings():
    assert [e['type'] for e in parse_markdown('#hashtag is a word here')] == ['paragraph']
    assert [e['type'] for e in parse_markdown('Text first' + chr(10) + '    # a comment in indented code')] == ['paragraph']
    assert [e['type'] for e in parse_markdown('### Real heading')] == ['heading']


def test_unreadable_counts_files_no_parser_reads(tmp_path):
    from evaluation.parse import unreadable
    for name in ['a.md', 'b.txt', 'c.pdf', 'd.PDF', 'e.docx']:
        (tmp_path / name).write_text('x', encoding='utf-8')
    assert unreadable(tmp_path) == {'.pdf': 2, '.docx': 1}
