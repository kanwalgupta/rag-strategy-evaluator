# RAG Strategy Evaluator

A tool that measures which retrieval strategy actually works for a given set of documents.

Given a folder of documents and a test set of questions with known answer locations, it runs several retrieval strategies (chunk sizes, keyword, semantic, hybrid, agentic), scores each with deterministic metrics first (recall at a fixed text budget, recall@k, MRR), and produces a ranked table plus the winning configuration.

Built in Marina Wyss's Launchpad Build Cohort (Oct–Nov 2026). AutoRAG exists and does something similar; this is a from-scratch harness and a comparison study, not a competing product.

## Status

Week 1 (done): the test set and the grading rules.
Week 2 (in progress): the grader and the chunker are written and tested; searches and the run command come next.

## What's here

| Path | What it is |
|---|---|
| `evaluation/GRADING_RULES.md` | How search results are graded: what counts as a hit, the metrics, edge cases, and how questions are labeled. Starts with a one-page summary. |
| `evaluation/DATA_NOTES.md` | What's in the test set, how it was checked, hard cases, label fixes, what's missing. |
| `evaluation/squad/docs/` | The corpus: 32 Wikipedia articles from SQuAD v2, one file per article — 20 the questions come from, plus 12 close-topic distractor articles. |
| `evaluation/squad/questions*.jsonl` | The test set: 87 questions, each with the file and character positions of its answer. |
| `evaluation/build_squad_set.py` | Builds the corpus and the SQuAD questions from `rajpurkar/squad_v2`. |
| `evaluation/check_questions.py` | Checks every question against the grading rules. |
| `evaluation/grader.py` | The grader: compares returned chunk positions with answer positions (half rule, any/all, found in top k, reciprocal rank). |
| `evaluation/chunker.py` | Cuts each file into 500-token chunks (bge-small's tokenizer, 10% overlap) with exact character positions. |
| `tests/` | Unit tests for the grader and the chunker. |
| `evaluation/word_overlap.py` | How much of each question's wording appears in its answer paragraph (rough leakage check). |
| `docs/DECISIONS.md` | Decision log, current status, and open questions. |

## Run

Setup (Python 3.12), once:

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt     # Windows; on Mac/Linux use .venv/bin/python
```

`check_questions.py` and `word_overlap.py` need only standard Python. The first test run downloads bge-small's tokenizer (pinned version, a few MB).

```
python evaluation/build_squad_set.py     # rebuild corpus + SQuAD questions (downloads SQuAD v2 the first time)
python evaluation/check_questions.py     # check all questions; prints counts and "All rows pass."
python evaluation/word_overlap.py        # question-vs-passage word overlap, SQuAD vs hand-written
python -m pytest -q                      # all unit tests (grader and chunker)
```

SQuAD v2 and the Wikipedia text are licensed CC BY-SA 4.0.
