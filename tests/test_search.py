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


# --- re-ranking: a fake cross-encoder, so the order is set by hand and no model is loaded -------------------------
from evaluation.search import RERANK_MODEL, RERANK_MODELS, RERANK_REVISION, RerankSearch, reorder


class FakeFirstStage:
    """Returns a fixed ranked list, whatever the question."""
    def __init__(self, ranked):
        self.ranked = ranked

    def search(self, question):
        return list(self.ranked)


class FakeReranker:
    """Scores a pair by the number written in the chunk text after "score="; records every call."""
    def __init__(self):
        self.calls = []

    def predict(self, pairs, **kw):
        self.calls.append(pairs)
        return np.array([float(text.split("score=")[1]) for _, text in pairs])


def scored(scores, ids=None):
    ids = ids if ids is not None else range(len(scores))
    return [{"id": i, "text": f"chunk {i} score={s}"} for i, s in zip(ids, scores)]


def test_rerank_reorders_the_top_n_by_score_and_keeps_the_rest_in_order():
    ranked = scored([1, 5, 3, 9, 7, 2])                 # first stage order: ids 0..5
    out = RerankSearch(FakeFirstStage(ranked), FakeReranker(), candidates=4).search("q")
    assert [c["id"] for c in out] == [3, 1, 2, 0, 4, 5]   # top 4 by score 9, 5, 3, 1; then 4, 5 as they were


def test_rerank_reads_only_the_top_n_with_the_question():
    ranked, fake = scored([1, 2, 3, 4, 5]), FakeReranker()
    RerankSearch(FakeFirstStage(ranked), fake, candidates=3).search("Where?")
    assert fake.calls == [[("Where?", ranked[0]["text"]), ("Where?", ranked[1]["text"]), ("Where?", ranked[2]["text"])]]


def test_rerank_equal_scores_go_by_chunk_id_not_first_stage_order():
    ranked = scored([4, 4, 4, 8], ids=[7, 2, 5, 9])
    out = RerankSearch(FakeFirstStage(ranked), FakeReranker(), candidates=4).search("q")
    assert [c["id"] for c in out] == [9, 2, 5, 7]


def test_rerank_with_fewer_candidates_than_n_reorders_them_all():
    ranked = scored([1, 3, 2])
    out = RerankSearch(FakeFirstStage(ranked), FakeReranker(), candidates=20).search("q")
    assert [c["id"] for c in out] == [1, 2, 0]


def test_rerank_of_an_empty_list_is_empty_and_calls_no_model():
    fake = FakeReranker()
    assert RerankSearch(FakeFirstStage([]), fake, candidates=20).search("q") == []
    assert fake.calls == []


def test_rerank_returns_the_same_chunks_as_the_first_stage():
    ranked = scored([float(i % 7) for i in range(50)])
    out = RerankSearch(FakeFirstStage(ranked), FakeReranker(), candidates=20).search("q")
    assert sorted(c["id"] for c in out) == list(range(50)) and out[20:] == ranked[20:]


def test_reorder_with_no_scores_keeps_the_list():
    ranked = scored([3, 1, 2])
    assert reorder(ranked, []) == ranked


def test_rerank_model_is_pinned_to_an_exact_commit():
    assert RERANK_MODEL == "BAAI/bge-reranker-base"
    assert RERANK_REVISION == "2cfc18c9415c912f9d8155881c133215df768a70"
    assert RERANK_MODELS["BAAI/bge-reranker-v2-m3"] == "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
    assert all(len(r) == 40 and all(ch in "0123456789abcdef" for ch in r) for r in RERANK_MODELS.values())


def test_load_reranker_asks_for_the_pinned_revision_and_raw_scores(monkeypatch):
    import sentence_transformers
    from evaluation.search import RERANK_MAX_LENGTH, load_reranker
    seen = {}
    monkeypatch.setattr(sentence_transformers, "CrossEncoder", lambda name, **kw: seen.update(name=name, **kw) or "model")
    assert load_reranker() == "model"
    assert seen["name"] == RERANK_MODEL and seen["revision"] == RERANK_REVISION and seen["device"] == "cpu"
    assert seen["max_length"] == RERANK_MAX_LENGTH == 512                # base reads at most 512 tokens
    assert type(seen["activation_fn"]).__name__ == "Identity"          # no sigmoid: confident pairs can't round to a tie
    load_reranker("BAAI/bge-reranker-v2-m3", RERANK_MODELS["BAAI/bge-reranker-v2-m3"])
    assert seen["name"] == "BAAI/bge-reranker-v2-m3" and seen["revision"].startswith("953dc6f")
    assert seen["max_length"] == 1024                                   # v2-m3 reads a whole 500-token chunk


def _cached(model, revision):
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(model, "config.json", revision=revision), str)
    except Exception:
        return False


@pytest.mark.skipif(not _cached(RERANK_MODEL, RERANK_REVISION), reason="the re-ranker model is not downloaded here")
def test_the_real_reranker_puts_the_answering_chunk_first():
    from evaluation.search import load_reranker
    first = FakeFirstStage(CHUNKS)                                       # Normandy chunk second in the first stage
    out = RerankSearch(first, load_reranker(), candidates=4).search("Where did the Normans live?")
    assert out[0]["id"] == 1