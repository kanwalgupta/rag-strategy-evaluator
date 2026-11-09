# What runs on every push (GitHub Actions, inside the Docker image): free and local, no API key.
set -e
echo "== unit tests"
python -m pytest -q
echo "== every question against the grading rules"
python evaluation/check_questions.py
echo "== a small evaluation: SQuAD, 500-token chunks, every search (the grading check)"
python -m evaluation.run --corpus squad --chunking size-500
python ci/expect.py
