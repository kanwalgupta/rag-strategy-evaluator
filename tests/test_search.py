# Unit tests for the three searches. Tiny made-up chunks, so the right order is obvious by eye.
import math

import numpy as np
import pytest

from evaluation.search import BM25Search, EmbeddingSearch, random_search, words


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
    assert len(result) == 50                                            # the number itself, not the constant
    assert len({c["id"] for c in result}) == 50


# --- random order ----------------------------------------------------------------------------------------
def test_random_is_the_same_every_run_for_the_same_question():
    assert random_search("sq-001", CHUNKS) == random_search("sq-001", CHUNKS)


def test_random_differs_between_questions():
    many = make_chunks([f"c{i}" for i in range(60)])
    assert random_search("sq-001", many) != random_search("sq-002", many)


def test_random_returns_each_chunk_at_most_once():
    many = make_chunks([f"c{i}" for i in range(60)])
    result = random_search("sq-001", many)
    assert len(result) == 50 and len({c["id"] for c in result}) == 50


# --- bge-small (loads the real model; the first run downloads it) ----------------------------------------
@pytest.fixture(scope="module")
def bge_cache(tmp_path_factory):
    return tmp_path_factory.mktemp("cache")


@pytest.fixture(scope="module")
def bge(bge_cache):
    return EmbeddingSearch(CHUNKS, cache_dir=bge_cache)


def test_bge_finds_the_chunk_by_meaning_without_shared_words(bge):
    # "settled" and "Frankish territory" appear in no chunk; the Normandy chunk should still win on meaning
    assert bge.search("Which people settled in northern Frankish territory?")[0]["id"] == 1


def test_bge_saved_vectors_are_reused_and_identical(bge, bge_cache):
    files = list(bge_cache.glob("bge_small_*.npy"))
    assert len(files) == 1                                              # saved once
    again = EmbeddingSearch(CHUNKS, cache_dir=bge_cache)                # loads from the file
    assert np.array_equal(again.vectors, bge.vectors)


def test_bge_same_question_same_order(bge):
    q = "rivers in Europe"
    assert [c["id"] for c in bge.search(q)] == [c["id"] for c in bge.search(q)]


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

# --- hybrid: reciprocal rank fusion (the worked example from the explanation) -----------------------------
from evaluation.search import HybridSearch, rrf


def test_rrf_matches_the_worked_example_by_hand():
    A, B, C, D = ({"id": i} for i in range(4))
    bm25_list, bge_list = [A, B, C], [C, A, D]
    merged = rrf([bm25_list, bge_list])
    assert [c["id"] for c, _ in merged] == [0, 2, 1, 3]                  # A, C, B, D
    points = dict((c["id"], p) for c, p in merged)
    assert points[0] == pytest.approx(1 / 61 + 1 / 62)                   # A: rank 1 + rank 2 = 0.03252
    assert points[2] == pytest.approx(1 / 63 + 1 / 61)                   # C: rank 3 + rank 1 = 0.03226
    assert points[1] == pytest.approx(1 / 62)                            # B: only in the BM25 list
    assert points[3] == pytest.approx(1 / 63)                            # D: only in the bge list


def test_rrf_gives_both_lists_equal_say_and_breaks_ties_by_id():
    X, Y = {"id": 5}, {"id": 2}
    merged = rrf([[X, Y], [Y, X]])                                       # each first in one list: equal points
    assert [c["id"] for c, _ in merged] == [2, 5]


def test_hybrid_finds_both_the_keyword_match_and_the_meaning_match(bge):
    hybrid = HybridSearch(BM25Search(CHUNKS), bge)
    top2 = [c["id"] for c in hybrid.search("Which people settled in Normandy?")[:2]]
    assert 1 in top2                                                     # the Normans chunk comes first or second


def test_hybrid_list_is_at_most_50_with_no_repeats(bge_cache):
    many = make_chunks([f"chunk number {i} about rivers" for i in range(80)])
    hybrid = HybridSearch(BM25Search(many), EmbeddingSearch(many, cache_dir=bge_cache))
    result = hybrid.search("rivers")
    assert len(result) == 50 and len({c["id"] for c in result}) == 50