# RAG Strategy Evaluator

A tool that measures which retrieval strategy actually works for a given set of documents.

Given a folder of documents and a test set of questions with known answer locations, it runs several retrieval strategies (chunk sizes, keyword, semantic, hybrid, agentic), scores each with deterministic metrics first (recall at a fixed text budget, recall@k, MRR), and produces a ranked table plus the winning configuration.

Built in Marina Wyss's Launchpad Build Cohort (Oct–Nov 2026). AutoRAG exists and does something similar; this is a from-scratch harness and a comparison study, not a competing product.

## Status

Week 1 (done): the test set and the grading rules.
Week 2 (done, PR #2): grader, chunker, three searches (random, BM25, bge-small) and the run command.
Week 3 (in progress): FastAPI corpus, chunking variants, hybrid search. The plan is in `docs/DECISIONS.md`.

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
| `evaluation/parse.py` | Turns a document into typed pieces (heading, paragraph, code, list, table, box) with exact positions; plain text and Markdown. |
| `evaluation/chunker.py` | Two ways to cut documents, both with exact character positions: by size (up to 500 bge tokens, 10% overlap, only between words) and by structure (sections and whole units: an intro paragraph stays with its code, list, table or box). |
| `evaluation/search.py` | The searches: random order (ruler check), BM25 keyword search, bge-small search by meaning, and hybrid (both merged by reciprocal rank fusion). |
| `evaluation/run.py` | One command: for each corpus and chunking (500, 200, structure), runs random / BM25 / bge-small / hybrid, grades, and prints tables split by group, where the answer sits and question kind, with comparisons to BM25 and search speed; saves results to `results/`. |
| `evaluation/labeling/` | Question-only packs for checking that two labelers agree (Marina's PR #1 comment 12). |
| `tests/` | Unit tests for the grader, chunker, searches and table arithmetic. |
| `evaluation/fastapi/docs/` | The second corpus: 98 pages of the FastAPI docs (tutorial, advanced and the top-level overview pages), with the code examples inserted; FastAPI's MIT licence in `evaluation/fastapi/LICENSE`. |
| `evaluation/build_fastapi_set.py` | Builds that corpus from one pinned FastAPI commit. |
| `evaluation/word_overlap.py` | How much of each question's wording appears in its answer paragraph (rough leakage check). |
| `docs/DECISIONS.md` | Decision log, current status, and open questions. |

## Run

Setup (Python 3.12), once:

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt     # Windows; on Mac/Linux use .venv/bin/python
```

`check_questions.py` and `word_overlap.py` need only standard Python. The first test run downloads bge-small (pinned version, about 130 MB).

```
python evaluation/build_squad_set.py     # rebuild corpus + SQuAD questions (downloads SQuAD v2 the first time)
python evaluation/build_fastapi_set.py   # rebuild the FastAPI corpus from the pinned commit (needs git)
python evaluation/check_questions.py     # check all questions; prints counts and "All rows pass."
python evaluation/word_overlap.py        # question-vs-passage word overlap, SQuAD vs hand-written
python -m pytest -q                      # all unit tests (grader, chunker, searches, table)
python -m evaluation.run                 # every corpus x chunking x search on the dev questions: print and save the tables
```

SQuAD v2 and the Wikipedia text are licensed CC BY-SA 4.0.
