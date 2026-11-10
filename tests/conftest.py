# Shared by every test file. A run in a test reranks with a small fake model instead of the real re-ranker (about 1 GB to
# download, and seconds per question on a CPU); tests/test_search.py tests the re-ranking itself, and the real model
# where it is downloaded.
import numpy as np
import pytest

from evaluation.search import words


class WordOverlapReranker:
    """Scores a (question, chunk) pair by the number of different question words the chunk holds."""
    def predict(self, pairs, **kw):
        return np.array([float(len(set(words(q)) & set(words(text)))) for q, text in pairs])


@pytest.fixture(autouse=True)
def fake_reranker_in_runs(monkeypatch):
    import evaluation.run
    monkeypatch.setattr(evaluation.run, "load_reranker", lambda *a, **kw: WordOverlapReranker())
