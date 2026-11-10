# RAG Strategy Evaluator

A tool that measures which retrieval strategy actually works for a given set of documents.

Given a folder of documents and a test set of questions with known answer locations, it runs several retrieval strategies (chunk sizes, keyword, semantic, hybrid, re-ranking; agentic retrieval is planned), scores each with deterministic metrics first (recall at a fixed text budget, recall@k, MRR, with margins of error), and produces a ranked table with a recommended setup per question group and a winning-configuration file (the config with the recommended setup). Optionally it also writes answers from each setup and grades them with an LLM judge checked against hand labels, and it can write its own test questions.

Built in Marina Wyss's Launchpad Build Cohort (Oct–Nov 2026). AutoRAG exists and does something similar; this is a from-scratch harness and a comparison study, not a competing product.

## Status

Week 1 (done): the test set and the grading rules.
Week 2 (done, PR #2): grader, chunker, three searches (random, BM25, bge-small) and the run command.
Week 3 (done, PR #3, merged 2026-10-28): FastAPI corpus and 107 labeled questions, 200-token and structure chunking, hybrid search, the text budget, margins of error, and a recommendation per question group (REPORT.md).
Weeks 4–5 (PR #4 and #5 combined): the question writer (one-page questions work, 79% usable in a fresh review; questions needing several pages stay below the 70% bar and are not scored); answers from all nine compared setups, 60 hand labels and an LLM judge checked against them (Gemini 4 Argon: 88–93% agreement); answer scores per setup; a config file for one's own documents, fast and full mode, and the winning-configuration file; re-ranking; pooling of answer keys; a results page; Docker + GitHub Actions. Not built: agentic retrieval and a second embedding model (after the Nov 10 freeze). The plan, every decision and the open items are in `docs/DECISIONS.md`.

## Results so far (directional: small groups)

Main score: the share of questions whose answer is inside the first 2,000 tokens of search results (the same amount of text for every chunk size).

| Question group | Answerable (dev) | Best setup on dev | Score | BM25, 500-token chunks | Holdout (scored once) |
|---|---|---|---|---|---|
| FastAPI, my questions | 20 | structure chunks + bge-small | 65% | 45% | 9 questions: all setups 56% except BM25 and bge-small at 500 tokens (44%); too few to separate |
| FastAPI, LLM-written | 39 | structure chunks + re-ranking (tied at 79% with structure + hybrid; picked on its higher MRR, 0.59 vs 0.53, at about 6.5 s per question vs 25 ms) | 79% | 62% | 16 questions: best 500-token chunks + hybrid 75%; the dev pick 69%, not clearly worse |
| SQuAD | 28 | 500-token chunks + hybrid | 100% | 93% | 12 questions: 6 of 9 setups at 100%, the rest 92%; none clearly worse |

Dev run: `results/2026-11-10_004942_dev`. FastAPI is much harder than SQuAD. There, smaller single-section chunks and search by meaning (alone or mixed with keywords) do best, and keyword search alone is clearly worse on the LLM-written questions. Re-ranking hybrid's top 20 is clearly better than hybrid alone only for the LLM-written questions at 500-token chunks (67% to 77%); elsewhere the difference could be luck. All 59 FastAPI questions together pick structure chunks + bge-small (75%).

Answer quality (75 FastAPI dev questions x 9 setups, judged by Gemini 4 Argon, `results/2026-11-09_153031_answer_scores`): the best setups give a good answer (faithful and correct) 61% of the time, two setups are clearly worse, and the ranking agrees with the search scores. The judge agrees with my 60 hand labels 93% on faithful and 88% on correct, but it is lenient on correctness: it calls 6 of the 28 answers I marked partly or wrong correct, so these shares are likely somewhat generous.

Each run writes `results/<date>_<split>/REPORT.md` (a plain-language summary) plus CSV files; `results/` is not pushed, so run the command to reproduce.

## What's here

| Path | What it is |
|---|---|
| `evaluation/GRADING_RULES.md` | How search results are graded: what counts as a hit, the metrics, edge cases, and how questions are labeled. Starts with a one-page summary. |
| `evaluation/DATA_NOTES.md` | What's in both test sets, how they were made, labeled and checked, hard cases, label fixes, what's missing. |
| `evaluation/squad/docs/` | The corpus: 32 Wikipedia articles from SQuAD v2, one file per article — 20 the questions come from, plus 12 close-topic distractor articles. |
| `evaluation/squad/questions*.jsonl` | The SQuAD test set: 87 questions, each with the file and character positions of its answer. |
| `evaluation/fastapi/questions.jsonl` | The FastAPI test set: 107 questions (40 written by me, 67 LLM-written in my style), each with its kind, answer positions and notes on how it was labeled. |
| `evaluation/build_squad_set.py` | Builds the corpus and the SQuAD questions from `rajpurkar/squad_v2`. |
| `evaluation/check_questions.py` | Checks every question against the grading rules. |
| `evaluation/grader.py` | The grader: compares returned chunk positions with answer positions (half rule, any/all, found in top k, reciprocal rank). |
| `evaluation/parse.py` | Turns a document into typed pieces (heading, paragraph, code, list, table, box) with exact positions; plain text and Markdown. |
| `evaluation/chunker.py` | Two ways to cut documents, both with exact character positions: by size (500 or 200 bge tokens, 10% overlap, only between words) and by structure (sections and whole units: an intro paragraph stays with its code, list, table or box). |
| `evaluation/search.py` | The searches: random order (ruler check), BM25 keyword search, bge-small search by meaning, hybrid (both merged by reciprocal rank fusion), and rerank (hybrid's top 20 reordered by a local re-ranker model, BAAI/bge-reranker-base pinned to one version; the larger bge-reranker-v2-m3, about 3x slower on a CPU, as a setting). |
| `evaluation/run.py` | One command: for each corpus and chunking (500, 200, structure), runs random / BM25 / bge-small / hybrid / rerank, grades, and prints tables split by group, answer shape, where the answer sits, question kind and tag, with comparisons to BM25 (sign test, bootstrap range) and search speed. Recommends a setup per question group and saves REPORT.md and CSV files to `results/` (not pushed); REPORT.md also counts each group's confirmation questions by Yes and No. Files no parser reads are reported. |
| `evaluation/labeling/` | Question-only packs for checking that two labelers agree (Marina's PR #1 comment 12). |
| `tests/` | Unit tests for the grader, parser, chunker, searches, token counting, checker rules, tables and the recommendation, the answer step, the label page, pooling, the judge, the config file, full mode, the results page and the question writer (595 tests; the writer's model-path tests run only in the writer environment from `requirements-writer.txt` and are skipped in the main environment and in CI). |
| `evaluation/tokens.py` | Counts tokens with gpt-4o-mini's tokenizer, for the text budget. |
| `evaluation/splits.py` | The seeded dev/holdout split rule, checked by `check_questions.py`. |
| `evaluation/rare_word_check.py` | Does BM25's lead on SQuAD come from rare-word questions? (reads the latest results run) |
| `evaluation/fastapi/docs/` | The second corpus: 98 pages of the FastAPI docs (tutorial, advanced and the top-level overview pages), with the code examples inserted; FastAPI's MIT licence in `evaluation/fastapi/LICENSE`. |
| `evaluation/build_fastapi_set.py` | Builds that corpus from one pinned FastAPI commit. |
| `evaluation/word_overlap.py` | How much of each question's wording appears in its answer paragraph, for SQuAD and FastAPI (rough leakage check; also checks the `paraphrase` tag). |
| `evaluation/answers.py` | The answer step: for every question and every compared setup, the passages the search hands over (same 2,000-token budget) go to one fixed writer model, gpt-4o-mini, and its answer is saved with its passages, tokens and cost. Paid (675 FastAPI answers cost $0.28); needs `OPENAI_API_KEY` in `.env`. |
| `evaluation/judge.py`, `prompts/judge_*.txt` | The answer judge: two calls per answer (is every claim backed by a quote from the passages? is the answer correct against the key?), tested against my 60 hand labels; Gemini 4 Argon was chosen. Paid; needs `GEMINI_API_KEY` in `.env`. |
| `evaluation/answer_scores.py` | Judges every written answer once (or 3 times with a majority, `--judge-runs 3`) and compares the nine setups by good answers (faithful and correct), with a 10% repeat check of the judge. Saves each verdict as it arrives; `--resume` judges only what a run is missing; `--estimate` prints the cost without calling anything. Paid (675 answers: $16.63). |
| `evaluation/pool.py` | Pooled judgments: every passage the compared setups hand over that lacks a needed piece is shown to a judge (Claude Sonnet 5.5), whose quotes Python checks in the file; an accepted place is added at every place holding exactly the same text, into `<questions>_pooled.jsonl` next to the questions file. One command, in the writer environment: `python -m evaluation.pool all --corpus fastapi --questions <file> --budget 1` (paid). `python -m evaluation.run` grades with a pooled key when it matches its questions file and says so in REPORT.md (`--no-pooled` to turn off). |
| `prompts/` | Every prompt sent to a model, as versioned files: the answer step (`answer_v1.txt`), the judge, and the question writer (`<step>_v1.txt`). A changed prompt gets a new file, never an edit; every run records which files it used. |
| `evaluation/label.py`, `evaluation/label_page.html` | A local page for hand-labeling 60 written answers, blind to the setup; labels go to `evaluation/fastapi/answer_labels.jsonl`. They are the reference the answer judge is checked against. |
| `evaluation/fastapi/answer_sample.jsonl`, `evaluation/fastapi/answer_labels.jsonl` | The 60 answers picked for hand labels (all 33 trap questions + 27 drawn with seed 42) and my labels, one line per click. Final labels: faithful 44 yes / 16 no; correct 32 / partly 16 / wrong 12. |
| `evaluation/writer/` | The question writer: writes a test set with answer positions for a documents folder in `evaluation/<name>/docs` that has a reader profile in `evaluation/writer/settings.py` (FastAPI and SQuAD so far). Paid (OpenAI, Anthropic and TypeSafe AI's JEV); needs `requirements-writer.txt`. Questions answered from one page work; questions needing several pages are a known limit. Comparison questions that state a claim to confirm or deny are tagged `confirmation` and kept only with an accurate key. `python -m evaluation.writer.exam --dry-run` shows what the checker exam would ask the wording gate (the exam files are local). |
| `config.example.toml`, `evaluation/config.py`, `evaluation/full.py` | Every setting of a run, commented. Copy it, name your documents folder and questions file, and run `python -m evaluation.run --config my.toml` (fast: search scores only, free) or add `--mode full` (also writes and judges answers; paid, refused unless `spending.budget_usd` covers the printed estimate; `--resume results/<folder>` finishes a stopped run). The results folder also holds `winning_config.toml`, picked on all questions together. Bad or unknown settings are rejected with a plain message. |
| `evaluation/site.py`, `site/index.html`, `.github/workflows/pages.yml` | The results page: one static HTML file built from results folders (every number read from the files, each table names its source), committed because `results/` is not pushed; deployed to GitHub Pages by a manual workflow once the repo is public. Rebuild: `python -m evaluation.site --search results/<run>_dev --answers results/<run>_answer_scores`. |
| `Dockerfile`, `ci/check.sh`, `.github/workflows/ci.yml` | The project in one image; on every push GitHub runs the unit tests, the question checks and a small SQuAD evaluation inside it (free, no API key). |
| `evaluation/confirmation.py` | Reads the Yes or No of a confirmation question's answer key and counts them per question group for REPORT.md. |
| `requirements.txt`, `requirements-writer.txt` | Exact library versions: the main environment, and the question writer's (which also runs pooling). |
| `docs/DECISIONS.md` | The plan, where things stand, every decision with its date and reason, and the open items (including the questions asked of the coach). |

## Run

Setup (Python 3.12), once:

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt     # Windows; on Mac/Linux use .venv/bin/python
```

`check_questions.py` and `word_overlap.py` need only standard Python. The first test run downloads bge-small (pinned version, about 130 MB) and gpt-4o-mini's tokenizer file (tiktoken). Use the venv's python (`.venv\Scripts\python.exe` on Windows, `.venv/bin/python` elsewhere) or activate the venv first.

```
python evaluation/build_squad_set.py     # rebuild corpus + SQuAD questions (downloads SQuAD v2 the first time)
python evaluation/build_fastapi_set.py   # rebuild the FastAPI corpus from the pinned commit (needs git)
python evaluation/check_questions.py     # check all questions; prints counts and "All rows pass."
python evaluation/word_overlap.py        # question-vs-passage word overlap, SQuAD and FastAPI
python -m pytest -q                      # all unit tests
python -m evaluation.run                 # every corpus x chunking x search on the dev questions: tables, REPORT.md, CSVs
                                         #   (rerank downloads a ~1 GB model and takes about 50 min on a CPU; leave it out
                                         #    with --methods random BM25 bge-small hybrid)
python -m evaluation.run --config my.toml               # your own documents and questions (fast mode, free)
python -m evaluation.run --config my.toml --mode full   # plus answers and the judge (paid; set spending.budget_usd)
python -m evaluation.run --split holdout # the held-back questions: once, at the end of a week that tuned on dev
python -m evaluation.answers             # written answers, FastAPI dev questions x 9 setups (paid, a few cents)
python -m evaluation.label               # the hand-labeling page at http://localhost:8765
python -m evaluation.judge --budget 15   # test judge candidates on the 60 hand labels (paid)
python -m evaluation.answer_scores --budget 20   # judge every written answer, compare setups (paid; --estimate is free)
```

Or with Docker, no Python setup needed:

```
docker build -t rag-eval .
docker run --rm rag-eval                                 # tests, question checks and a small SQuAD run (what CI runs)
docker run --rm rag-eval python -m evaluation.run        # the full search comparison
```

SQuAD v2 and the Wikipedia text are licensed CC BY-SA 4.0.
