# The searches (week 2; then hybrid and re-ranking). Each takes a question and the list of chunks and returns the chunks
# ranked best first, at most 50 (GRADING_RULES section 6: top k uses the first 10, the text budget reads to 50).
# Ties in score are broken by chunk id (the chunk's position in the corpus), so every run gives the same order.
import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np

from evaluation.chunker import MODEL, MODEL_REVISION

LIST_LENGTH = 50
CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"           # git-ignored


def _rank(scores, chunks):
    """Chunks sorted by score, highest first; equal scores keep corpus order (lower id first)."""
    order = sorted(range(len(chunks)), key=lambda i: (-scores[i], chunks[i]["id"]))
    return [chunks[i] for i in order[:LIST_LENGTH]]


# --- 1. random order: the ruler check (GRADING_RULES section 6) -------------------------------------------
def random_search(question_id, chunks, seed=42):
    """A random order of the chunks. Same question id + seed gives the same order every run."""
    rng = random.Random(f"{seed}-{question_id}")
    order = list(range(len(chunks)))
    rng.shuffle(order)
    return [chunks[i] for i in order[:LIST_LENGTH]]


# --- 2. BM25: keyword search, the baseline to beat ---------------------------------------------------------
def words(text):
    """Lowercase words and numbers; punctuation dropped. "Normandy, a Region!" -> ["normandy", "a", "region"]."""
    return re.findall(r"\w+", text.lower())


class BM25Search:
    def __init__(self, chunks):
        from rank_bm25 import BM25Okapi
        self.chunks = chunks
        self.index = BM25Okapi([words(c["text"]) for c in chunks])     # default settings: k1 = 1.5, b = 0.75

    def search(self, question):
        return _rank(self.index.get_scores(words(question)), self.chunks)


# --- 3. bge-small: search by meaning, one local model --------------------------------------------------------
# bge v1.5's model card recommends this instruction in front of short questions searched against passages.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class EmbeddingSearch:
    def __init__(self, chunks, cache_dir=CACHE_DIR):
        from sentence_transformers import SentenceTransformer
        self.chunks = chunks
        self.model = SentenceTransformer(MODEL, revision=MODEL_REVISION, device="cpu")
        self.vectors = self._chunk_vectors(cache_dir)

    def _chunk_vectors(self, cache_dir):
        """One vector per chunk. Computed once and saved; reused while the model and the chunks are unchanged."""
        key = hashlib.sha256(json.dumps([MODEL_REVISION] + [c["text"] for c in self.chunks]).encode("utf-8")).hexdigest()[:16]
        path = Path(cache_dir) / f"bge_small_{key}.npy"
        if path.exists():
            return np.load(path)
        vectors = self.model.encode([c["text"] for c in self.chunks], normalize_embeddings=True, batch_size=32)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, vectors)
        return vectors

    def search(self, question):
        q = self.model.encode([QUERY_INSTRUCTION + question], normalize_embeddings=True)[0]
        scores = self.vectors @ q                                       # cosine similarity (vectors have length 1)
        return _rank(scores.tolist(), self.chunks)


# --- 4. hybrid: keyword + meaning, merged by reciprocal rank fusion (DECISIONS 2026-10-24) -----------------
RRF_K = 60                                            # the standard value (Cormack, Clarke & Büttcher, 2009)


def rrf(ranked_lists, k=RRF_K):
    """Merge ranked lists of chunks: a chunk at rank r in a list gets 1 / (k + r) points; points from all lists are
    added. Uses ranks only, because BM25 and cosine scores are on different scales. Equal say for every list.
    Returns (chunk, points) best first; ties broken by chunk id."""
    points, by_id = {}, {}
    for lst in ranked_lists:
        for r, c in enumerate(lst, start=1):
            points[c["id"]] = points.get(c["id"], 0.0) + 1 / (k + r)
            by_id[c["id"]] = c
    order = sorted(points, key=lambda i: (-points[i], i))
    return [(by_id[i], points[i]) for i in order]


class HybridSearch:
    def __init__(self, bm25, embedding):
        self.bm25, self.embedding = bm25, embedding

    def search(self, question):
        merged = rrf([self.bm25.search(question), self.embedding.search(question)])
        return [c for c, _ in merged[:LIST_LENGTH]]


# --- 5. re-ranking: a second model reorders hybrid's top candidates (DECISIONS section 1, "Re-ranking") ------------
# A cross-encoder reads the question and one chunk together and gives the pair a score; it is too slow to read every
# chunk, so it reads only the first stage's top candidates. Local and free; pinned to exact versions like bge-small.
# Measured on this project's CPU (2026-11-10, FastAPI chunks, 20 pairs per question): v2-m3 0.8 pairs/s on 500-token
# chunks (26 s per question), about 2.9 hours for the default run; base 2.5 pairs/s (8 s per question), about an hour.
# So base is the default and v2-m3, the stronger model, is a setting (search.rerank_model).
RERANK_MODEL = "BAAI/bge-reranker-base"                                   # the default
RERANK_REVISION = "2cfc18c9415c912f9d8155881c133215df768a70"               # exact version on Hugging Face
RERANK_MODELS = {RERANK_MODEL: RERANK_REVISION,                                                   # every pinned one
                 "BAAI/bge-reranker-v2-m3": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"}    # larger, about 3-4x slower
RERANK_CANDIDATES = 20                                # hybrid's top 20 are reordered
RERANK_MAX_LENGTH = 512                               # question + chunk in the model's tokens: base reads at most 512, so
                                                      # the end of a 500-token chunk can be cut (about half of them, by <= 50)
RERANK_MAX_LENGTHS = {"BAAI/bge-reranker-v2-m3": 1024}   # v2-m3 reads longer text: a 500-token chunk is never cut


def reorder(ranked, scores):
    """ranked = the first stage's list; scores[i] = the re-ranker's score for ranked[i], given for the first len(scores)
    chunks only. Those chunks are sorted by score, highest first (equal scores: lower chunk id first); the rest of the
    list follows unchanged, so the result holds the same chunks as ranked."""
    n = len(scores)
    top = sorted(range(n), key=lambda i: (-scores[i], ranked[i]["id"]))
    return [ranked[i] for i in top] + list(ranked[n:])


def load_reranker(model=RERANK_MODEL, revision=RERANK_REVISION):
    """The cross-encoder at its pinned version. Raw scores (no sigmoid), so two very confident pairs never round to the
    same 1.0 and tie."""
    import torch
    from sentence_transformers import CrossEncoder
    return CrossEncoder(model, revision=revision, device="cpu",
                        max_length=RERANK_MAX_LENGTHS.get(model, RERANK_MAX_LENGTH), activation_fn=torch.nn.Identity())


class RerankSearch:
    def __init__(self, first_stage, reranker, candidates=RERANK_CANDIDATES):
        self.first_stage, self.reranker, self.candidates = first_stage, reranker, candidates

    def search(self, question):
        ranked = self.first_stage.search(question)
        pairs = [(question, c["text"]) for c in ranked[:self.candidates]]
        scores = self.reranker.predict(pairs, batch_size=len(pairs), show_progress_bar=False).tolist() if pairs else []
        return reorder(ranked, scores)
