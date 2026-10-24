# The three searches for week 2. Each one takes a question and the list of chunks and returns the chunks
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
