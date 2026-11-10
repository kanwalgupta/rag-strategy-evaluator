# What runs on every push (GitHub Actions, inside the Docker image): free and local, no API key.
set -e
echo "== unit tests"
python -m pytest -q
echo "== every question against the grading rules"
python evaluation/check_questions.py
echo "== a small evaluation: SQuAD, 500-token chunks, every search but rerank (the grading check)"
# rerank is left out: its model is a 1 GB download not baked into the image, and it takes seconds per question on a CPU;
# its reordering is unit-tested with a fake model (tests/test_search.py)
python -m evaluation.run --corpus squad --chunking size-500 --methods random BM25 bge-small hybrid
python ci/expect.py
