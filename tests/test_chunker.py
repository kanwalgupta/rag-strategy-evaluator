# Unit tests for the chunker. They use bge-small's real tokenizer (downloaded once, then cached).
# Run from the repo root:  .\.venv\Scripts\python.exe -m pytest -q
import pytest

from evaluation.chunker import check_chunks, chunk_corpus, chunk_text, load_tokenizer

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
    # size 10, overlap 20% = 2 tokens: each chunk starts 8 tokens after the previous one
    chunks = chunk_text("N.txt", TEXT, tok, size=10, overlap_ratio=0.2)
    assert len(chunks) >= 2
    for a, b in zip(chunks, chunks[1:]):
        assert b["start"] < a["end"]                                    # they overlap
        shared = TEXT[b["start"]:a["end"]]
        assert token_count(tok, shared) == 2                            # by exactly 2 tokens


def test_overlap_is_a_percentage_of_chunk_size(tok):
    # 10% of 500 = 50 tokens, 10% of 100 = 10 tokens (DECISIONS 2026-10-19)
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


def test_real_corpus(tok):
    chunks, texts = chunk_corpus("evaluation/squad/docs", tok)          # runs check_chunks on every chunk
    assert len(texts) == 32
    assert [c["id"] for c in chunks] == list(range(len(chunks)))        # ids follow list order
    again, _ = chunk_corpus("evaluation/squad/docs", tok)
    assert [(c["doc"], c["start"], c["end"]) for c in again] == [(c["doc"], c["start"], c["end"]) for c in chunks]
