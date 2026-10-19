# Unit tests for the three searches. Tiny made-up chunks, so the right order is obvious by eye.
import math

import numpy as np
import pytest

from evaluation.search import LIST_LENGTH, BM25Search, EmbeddingSearch, random_search, words


def make_chunks(texts):
    return [{"id": i, "doc": "t.txt", "start": i * 100, "end": i * 100 + len(t), "text": t} for i, t in enumerate(texts)]


CHUNKS = make_chunks([
    "Prime numbers have exactly two divisors.",
    "The Normans lived in Normandy, a region in France.",
    "The Rhine flows through Switzerland and Germany.",
    "Steam engines powered the industrial revolution.",
])


# --- BM25 ------------------------------------------------------------------------------------------------
def test_words_lowercases_and_drops_punctuation():
    assert words("Normandy, a Region!") == ["normandy", "a", "region"]
    assert words("In 1973, oil") == ["in", "1973", "oil"]


def test_bm25_ranks_the_chunk_with_the_question_words_first():
    assert BM25Search(CHUNKS).search("Where did the Normans live?")[0]["id"] == 1


def test_bm25_ties_keep_corpus_order():
    # no chunk contains "zebra": every score is equal, so the order must be ids 0, 1, 2, 3 every time
    assert [c["id"] for c in BM25Search(CHUNKS).search("zebra")] == [0, 1, 2, 3]


def test_bm25_list_is_cut_at_50_and_has_no_repeats():
    many = make_chunks([f"chunk number {i} about rivers" for i in range(80)])
    result = BM25Search(many).search("rivers")
    assert len(result) == LIST_LENGTH
    assert len({c["id"] for c in result}) == LIST_LENGTH


# --- random order ----------------------------------------------------------------------------------------
def test_random_is_the_same_every_run_for_the_same_question():
    assert random_search("sq-001", CHUNKS) == random_search("sq-001", CHUNKS)


def test_random_differs_between_questions():
    many = make_chunks([f"c{i}" for i in range(60)])
    assert random_search("sq-001", many) != random_search("sq-002", many)


def test_random_returns_each_chunk_at_most_once():
    many = make_chunks([f"c{i}" for i in range(60)])
    result = random_search("sq-001", many)
    assert len(result) == LIST_LENGTH and len({c["id"] for c in result}) == LIST_LENGTH


# --- bge-small (loads the real model; the first run downloads it) ----------------------------------------
@pytest.fixture(scope="module")
def bge(tmp_path_factory):
    return EmbeddingSearch(CHUNKS, cache_dir=tmp_path_factory.mktemp("cache"))


def test_bge_finds_the_chunk_by_meaning_without_shared_words(bge):
    # "settled" and "Frankish territory" appear in no chunk; the Normandy chunk should still win on meaning
    assert bge.search("Which people settled in northern Frankish territory?")[0]["id"] == 1


def test_bge_saved_vectors_are_reused_and_identical(bge, tmp_path_factory):
    cache = tmp_path_factory.getbasetemp()
    files = list(cache.rglob("bge_small_*.npy"))
    assert len(files) == 1                                              # saved once
    again = EmbeddingSearch(CHUNKS, cache_dir=files[0].parent)          # loads from the file
    assert np.array_equal(again.vectors, bge.vectors)


def test_bge_same_question_same_order(bge):
    q = "rivers in Europe"
    assert [c["id"] for c in bge.search(q)] == [c["id"] for c in bge.search(q)]


# --- added after the deliberate-bug check (2026-10-19) -------------------------------------------------------
def test_list_length_is_50():
    many = make_chunks([f"chunk number {i} about rivers" for i in range(80)])
    assert len(BM25Search(many).search("rivers")) == 50                 # the number itself, not the constant


def test_bm25_score_matches_the_textbook_formula_by_hand():
    # Okapi BM25 for one query word: idf x tf x (k1 + 1) / (tf + k1 x (1 - b + b x doc_length / average_length))
    # with idf = ln((N - n + 0.5) / (n + 0.5)), k1 = 1.5, b = 0.75.
    docs = make_chunks(["the normans normans lived", "the rhine flows", "the steam engine", "prime numbers"])
    # "normans": in 1 of 4 chunks (n=1, N=4), twice in chunk 0 (tf=2), chunk 0 has 4 words, average 12/4 = 3
    idf = math.log((4 - 1 + 0.5) / (1 + 0.5))                          # ln(3.5 / 1.5) = 0.847
    expected = idf * 2 * 2.5 / (2 + 1.5 * (1 - 0.75 + 0.75 * 4 / 3))  # = 0.847 x 5 / 3.875 = 1.093
    scores = BM25Search(docs).index.get_scores(["normans"])
    assert scores[0] == pytest.approx(expected)
    assert scores[0] == pytest.approx(1.0933, abs=1e-4)
    assert list(scores[1:]) == [0, 0, 0]                                # the other chunks don't contain it


def test_bge_saved_vectors_are_not_reused_when_the_chunks_change(tmp_path):
    first = EmbeddingSearch(CHUNKS, cache_dir=tmp_path)
    changed = make_chunks(["Completely different text about volcanoes."] + [c["text"] for c in CHUNKS[1:]])
    second = EmbeddingSearch(changed, cache_dir=tmp_path)
    assert len(list(tmp_path.glob("bge_small_*.npy"))) == 2            # a new file, not the old one reused
    assert not np.array_equal(first.vectors[0], second.vectors[0])


def test_bge_question_gets_the_model_card_instruction(bge):
    seen = []
    real_encode = bge.model.encode
    bge.model.encode = lambda texts, **kw: (seen.extend(texts), real_encode(texts, **kw))[1]
    try:
        bge.search("Where did the Normans live?")
    finally:
        bge.model.encode = real_encode
    assert seen == ["Represent this sentence for searching relevant passages: Where did the Normans live?"]