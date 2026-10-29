# Unit tests for the chunker. They use bge-small's real tokenizer (downloaded once, then cached).
# Run from the repo root:  .\.venv\Scripts\python.exe -m pytest -q
from pathlib import Path

import pytest

from evaluation.chunker import check_chunks, chunk_corpus, chunk_text, load_tokenizer

DOCS = Path(__file__).resolve().parent.parent / "evaluation" / "squad" / "docs"
TEXT = "The Normans lived in Normandy, a region in France. They spoke French and were famous fighters."


@pytest.fixture(scope="module")
def tok():
    return load_tokenizer()


def token_count(tok, text):
    return len(tok(text, add_special_tokens=False)["input_ids"])


def test_short_text_is_one_chunk_with_exact_positions(tok):
    chunks = chunk_text("N.txt", TEXT, tok, size=500)
    assert len(chunks) == 1
    c = chunks[0]
    assert (c["start"], c["end"]) == (0, len(TEXT))
    assert TEXT[c["start"]:c["end"]] == c["text"]


def test_every_chunk_is_an_exact_slice_of_the_file(tok):
    for c in chunk_text("N.txt", TEXT, tok, size=6, overlap_ratio=0.0):
        assert TEXT[c["start"]:c["end"]] == c["text"]


def test_no_overlap_chunks_meet_without_gaps_or_repeats(tok):
    chunks = chunk_text("N.txt", TEXT, tok, size=6, overlap_ratio=0.0)
    for a, b in zip(chunks, chunks[1:]):
        assert a["end"] <= b["start"]                                   # no letter in two chunks
        assert TEXT[a["end"]:b["start"]].strip() == ""                  # only spaces between them, nothing lost


def test_overlap_repeats_the_last_tokens_of_the_previous_chunk(tok):
    # size 10, overlap 20% = 2 tokens (this text has no word split at its cut points)
    chunks = chunk_text("N.txt", TEXT, tok, size=10, overlap_ratio=0.2)
    assert len(chunks) >= 2
    for a, b in zip(chunks, chunks[1:]):
        assert b["start"] < a["end"]                                    # they overlap
        shared = TEXT[b["start"]:a["end"]]
        assert token_count(tok, shared) == 2                            # by exactly 2 tokens


def test_overlap_is_a_percentage_of_chunk_size(tok):
    # 10% of 500 = 50 tokens, 10% of 100 = 10 tokens (DECISIONS 2026-10-18)
    long_text = " ".join(["word"] * 1200)
    for size, expected in [(500, 50), (100, 10)]:
        a, b = chunk_text("w.txt", long_text, tok, size=size, overlap_ratio=0.10)[:2]
        assert token_count(tok, long_text[b["start"]:a["end"]]) == expected


def test_first_and_last_chunk_reach_the_ends_of_the_file(tok):
    chunks = chunk_text("N.txt", TEXT, tok, size=6, overlap_ratio=0.0)
    assert chunks[0]["start"] == 0
    assert chunks[-1]["end"] == len(TEXT)                               # last word not dropped


def test_empty_file_gives_no_chunks(tok):
    assert chunk_text("empty.txt", "", tok) == []


def test_check_catches_a_chunk_whose_text_does_not_match_the_file(tok):
    # e.g. the old line-ending bug: file and chunk positions disagree
    bad = [{"doc": "N.txt", "start": 0, "end": 11, "text": "The Normanz"}]
    with pytest.raises(ValueError):
        check_chunks(bad, tok, {"N.txt": TEXT})


def test_check_catches_a_chunk_too_long_for_bge(tok):
    long_text = " ".join(["word"] * 600)                                # 600 tokens > 512
    too_long = [{"doc": "w.txt", "start": 0, "end": len(long_text), "text": long_text}]
    with pytest.raises(ValueError):
        check_chunks(too_long, tok, {"w.txt": long_text})


@pytest.fixture(scope="module")
def corpus(tok):
    return chunk_corpus(DOCS, tok)                                       # runs check_chunks on every chunk


def test_real_corpus(tok, corpus):
    chunks, texts = corpus
    assert len(texts) == 32
    assert [c["id"] for c in chunks] == list(range(len(chunks)))        # ids follow list order
    docs_in_order = list(dict.fromkeys(c["doc"] for c in chunks))
    assert docs_in_order == sorted(docs_in_order)                        # files chunked in name order
    again, _ = chunk_corpus(DOCS, tok)
    assert [(c["doc"], c["start"], c["end"]) for c in again] == [(c["doc"], c["start"], c["end"]) for c in chunks]


def test_check_catches_a_chunk_with_no_letters(tok):
    with pytest.raises(ValueError):
        check_chunks([{"doc": "N.txt", "start": 5, "end": 5, "text": ""}], tok, {"N.txt": TEXT})


def test_whole_corpus_chunking_runs_the_check(tok, tmp_path):
    # chunk size 600 is over bge's 512 limit, so the check inside chunk_corpus must stop the run
    (tmp_path / "w.txt").write_text(" ".join(["word"] * 700), encoding="utf-8")
    with pytest.raises(ValueError):
        chunk_corpus(tmp_path, tok, size=600)


# --- boundaries (like Kanwal's B tests): exactly 500 tokens vs one more -----------------------------------
def test_exactly_500_tokens_is_one_chunk(tok):
    assert len(chunk_text("w.txt", " ".join(["word"] * 500), tok)) == 1


def test_501_tokens_is_two_chunks_the_second_holds_the_last_51(tok):
    text = " ".join(["word"] * 501)
    chunks = chunk_text("w.txt", text, tok)
    assert len(chunks) == 2
    assert token_count(tok, chunks[1]["text"]) == 51                   # starts at token 450 (500 - 50 overlap)


# --- unusual text: positions must still be exact (letters, not bytes) --------------------------------------
@pytest.mark.parametrize("text", [
    "Montréal and Zürich are cities. São Paulo too.",                    # accents
    "Emoji 🙂 here and 北京 there.",                                     # emoji and Chinese characters
    "   leading spaces then words   ",
    "https://example.com/a/very/long/url/without/spaces",
])
def test_unusual_text_keeps_exact_positions(tok, text):
    chunks = chunk_text("u.txt", text, tok, size=4, overlap_ratio=0.0)
    assert chunks
    for c in chunks:
        assert text[c["start"]:c["end"]] == c["text"]


def test_spaces_only_file_gives_no_chunks(tok):
    assert chunk_text("s.txt", "   \n  ", tok) == []

# --- cutting only between words (Marina's PR #2 review; DECISIONS 2026-10-21) -----------------------------
def test_a_cut_inside_a_word_moves_back_to_the_start_of_that_word(tok):
    # tokens: long | saint | got | ##tha | ##rd | tunnel. With 4 tokens per chunk the old cut was "long Saint Got|tha".
    text = "long Saint Gotthard Tunnel"
    chunks = chunk_text("a.txt", text, tok, size=4, overlap_ratio=0.0)
    assert [c["text"] for c in chunks] == ["long Saint", "Gotthard Tunnel"]


def test_a_word_longer_than_a_chunk_keeps_a_hard_cut_and_the_loop_ends(tok):
    text = "https://example.com/a/very/long/url/without/spaces"      # 18 tokens, no space anywhere
    chunks = chunk_text("u.txt", text, tok, size=4, overlap_ratio=0.25)
    assert 1 < len(chunks) < 20                                          # moves forward, finishes
    assert chunks[0]["start"] == 0 and chunks[-1]["end"] == len(text)   # nothing at either end left out
    for a, b in zip(chunks, chunks[1:]):
        assert b["start"] <= a["end"]                                    # no gap between chunks


def assert_cuts_between_words(tok, chunks, texts, size):
    for c in chunks:
        t = texts[c["doc"]]
        assert not (c["end"] < len(t) and t[c["end"] - 1].isalnum() and t[c["end"]].isalnum()), (c["doc"], c["end"])
        assert not (c["start"] > 0 and t[c["start"] - 1].isalnum() and t[c["start"]].isalnum()), (c["doc"], c["start"])
        assert token_count(tok, c["text"]) <= size                       # moving a cut back never makes a chunk longer


def test_real_corpus_no_chunk_starts_or_ends_inside_a_word(tok, corpus):
    assert_cuts_between_words(tok, *corpus, size=500)


def test_real_corpus_small_chunks_cut_between_words_too(tok):
    assert_cuts_between_words(tok, *chunk_corpus(DOCS, tok, size=50), size=50)


@pytest.mark.parametrize("size, ratio", [(3, 0.34), (4, 0.25), (5, 0.4), (6, 0.5), (8, 0.25)])
def test_long_words_never_leave_a_gap_or_lose_text(tok, size, ratio):
    # long words force the start-of-chunk search to move forward; it must never jump past the previous chunk's end
    text = " ".join(["Supercalifragilistic", "an", "Antidisestablishment", "is", "Pneumonoultramicroscopic", "ok"] * 6)
    chunks = chunk_text("w.txt", text, tok, size=size, overlap_ratio=ratio)
    assert chunks[0]["start"] == 0 and chunks[-1]["end"] == len(text)
    for a, b in zip(chunks, chunks[1:]):
        assert a["start"] < b["start"]                                   # always moves forward
        assert text[a["end"]:b["start"]].strip() == ""                   # at most a space between them: no text lost

# --- structure chunking (DECISIONS 2026-10-24): cut along the document's own structure ---------------------
from evaluation.chunker import chunk_structure

MD = """## Optional parameters

You can declare optional parameters, by setting their default to None:

```python
async def read_item(q: str | None = None):
    return q
```

Here, q is optional.

## Next section

A paragraph in another section."""


def texts(chunks):
    return [c["text"] for c in chunks]


def test_code_stays_with_its_intro_and_its_short_explanation(tok):
    first = chunk_structure("p.md", MD, tok)[0]["text"]
    assert first.startswith("## Optional parameters")
    assert "setting their default to None:" in first and "return q" in first and first.endswith("Here, q is optional.")


def test_a_heading_always_starts_a_new_chunk(tok):
    chunks = chunk_structure("p.md", MD, tok)
    assert len(chunks) == 2 and chunks[1]["text"].startswith("## Next section")


def test_whole_units_are_packed_but_never_split(tok):
    # size 30: the heading+intro+code+explanation unit is too big, so only it is cut by the size rule;
    # every chunk is still an exact slice and nothing outside blank space is left out
    chunks = chunk_structure("p.md", MD, tok, size=30)
    for c in chunks:
        assert MD[c["start"]:c["end"]] == c["text"]
        assert len(tok(c["text"], add_special_tokens=False)["input_ids"]) <= 30
    covered = set()
    for c in chunks:
        covered.update(range(c["start"], c["end"]))
    assert all(p in covered for p, ch in enumerate(MD) if not ch.isspace())


def test_a_paragraph_ending_with_a_colon_introduces_the_next_block_not_the_previous(tok):
    # a Markdown page without headings: each intro + block unit is its own chunk
    md = "Intro one:\n\n- a\n- b\n\nIntro two:\n\n```python\nx = 1\n```"
    assert texts(chunk_structure("p.md", md, tok)) == ["Intro one:\n\n- a\n- b", "Intro two:\n\n```python\nx = 1\n```"]


def test_plain_text_without_headings_is_one_paragraph_per_chunk(tok):
    text = "First paragraph here.\n\nSecond paragraph here."
    assert texts(chunk_structure("a.txt", text, tok)) == ["First paragraph here.", "Second paragraph here."]


def test_real_fastapi_corpus_structure_chunks_keep_every_intro_with_its_block(tok):
    from evaluation.parse import parse
    chunks, texts_ = chunk_corpus(DOCS.parent.parent / "fastapi" / "docs", tok, method="structure")   # runs check_chunks
    by_doc = {}
    for c in chunks:
        by_doc.setdefault(c["doc"], []).append(c)
    broken = 0
    for doc, text in texts_.items():
        els = parse(doc, text)
        for prev, e in zip(els, els[1:]):
            if e["type"] in {"code", "list", "table", "box"} and prev["type"] == "paragraph":
                together = any(c["start"] <= prev["start"] and e["end"] <= c["end"] for c in by_doc[doc])
                too_big = len(tok(text[prev["start"]:e["end"]], add_special_tokens=False)["input_ids"]) > 500
                broken += not (together or too_big)
    assert broken == 0

def test_a_long_paragraph_after_a_block_is_not_joined_to_it(tok):
    # only a short paragraph (at most 60 tokens) after a block explains it; a long one is its own unit
    long_para = " ".join(["This long paragraph talks about something else entirely."] * 12)
    md = "Intro:\n\n```python\nx = 1\n```\n\n" + long_para
    chunks = chunk_structure("p.md", md, tok, size=60)
    assert chunks[0]["text"] == "Intro:\n\n```python\nx = 1\n```"
