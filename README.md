# RAG Strategy Evaluator

**Which way of cutting and searching your documents actually finds the answers?** This tool measures it instead of
guessing.

By Kanwal Gupta ([GitHub](https://github.com/kanwalgupta)) · **Live results page:** https://rag-strategy-evaluator.netlify.app

**The headline.** On the FastAPI documentation, the common default, keyword search (BM25) on 500-token chunks, found
**14 to 20 points fewer answers than the best setup** in every question group, and the 95% range of every one of those
gaps stays above zero. On SQuAD's Wikipedia questions, 11 of 12 setups find 93% or more. So the right setup depends on
the documents, and a wrong choice is silent: the AI still answers, just from the wrong text. It has to be measured on
your own documents, and this tool makes that one command.

**Who it's for:** engineers building a RAG system (an AI that answers questions from a company's own documents) who
have to choose how to cut the documents and how to search them, usually by gut feel or a tutorial's defaults.

**What it does.** You give it a folder of documents and a set of test questions whose answers are marked in the
documents (file + character positions). It cuts the documents three ways, searches them five ways, and checks for every
question whether the answer is in the text the search hands over. Out comes a ranked table per question group, a
recommended setup, and a `winning_config.toml` you can copy into your RAG system
([an example report](examples/REPORT.md)). Optionally it also has an AI write answers from each setup and an AI judge
grade them, and it can write test questions for your documents itself. It compares and recommends; it does not build
your RAG.

Built in Marina Wyss's Launchpad Build Cohort (Oct–Nov 2026). The key decisions, with what else was considered, the
cost and what didn't work, are in [docs/DECISIONS.md](docs/DECISIONS.md); every dated decision is in
[docs/DECISION_LOG_FULL.md](docs/DECISION_LOG_FULL.md).

## What I found

Tested on two document sets: 98 pages of the FastAPI documentation (code, lists, tip boxes) with 107 hand-checked
questions plus 59 written by the tool itself, and 32 Wikipedia articles from SQuAD as a grading check.

![Best setup vs keyword search per question group](site/charts/search.svg)

- **Technical docs are much harder than Wikipedia.** The best setup finds 65–79% of FastAPI answers within the
  budget, against 100% on SQuAD.
- **Cutting by structure wins on technical docs.** "Structure chunks" (one section at a time, an intro sentence kept
  with the code or list it introduces) are the top or tied-top setup in all three FastAPI question groups.
- **Keyword search alone falls behind.** The common default, keyword search (BM25) on 500-token chunks, is 14 to 20
  points behind the best setup in every FastAPI group, and the range of the gap stays above zero each time (chart
  above). On the LLM-written and tool-written questions every keyword setup is clearly worse; on my 20 questions two
  keyword setups can't be told apart from the best.
- **Re-ranking rarely pays.** A re-ranker model reordering hybrid's top 20 was clearly better than hybrid in one place
  only (LLM-written questions, 500-token chunks: 67% to 77%), at about 7 s per question against 22 ms. Where it
  ties, the speed rule recommends the faster setup.
- **Questions that need several pieces are the open problem.** Of my 10 one-place questions, the best setup found all
  10. Of my 10 several-piece questions it found 3. None of the 12 setups found the other 7; in a test with a 4x larger
  budget, some setup found 4 of them. Stated as a limit below, with the techniques to try next.
- **Good search gives good answers.** When the 675 written answers were graded, the setups that search best also
  answer best:

![Good answers per setup](site/charts/answers.svg)

The best setups give a faithful and correct answer 61% of the time; two setups are clearly worse. These shares are
probably somewhat generous: the judge is lenient on correctness (next section).

## Why trust the numbers

Most RAG projects are a chatbot scored with an off-the-shelf eval. This project is the evaluation suite itself, and
each part of it was tested:

- **A ruler for luck.** A search that returns chunks in random order runs beside the real ones. It finds 0–10% of the
  FastAPI answers, so every score has a floor to be read against.
- **Answer keys are character positions** (file + start and end), not chunk numbers, so one key grades every way of
  cutting the documents. Code checks that each position cuts exactly the quoted text.
- **A fair budget.** Every setup hands over the same 2,000 tokens of text, so big and small chunks compete fairly.
- **Every score is plain Python with unit tests** (618 tests; a few more test files need the question writer's extra
  packages). AI models only write questions, answers and verdicts; they never compute a number.
- **Honest statistics.** Every gap comes with a 95% paired-bootstrap range; a gap whose range includes zero is called
  "could be luck", not a win.
- **A winner rule written down in advance.** The best score wins, and an exact tie goes to the higher MRR. A setup
  whose gap to the best could be luck wins instead only when the speed difference is real and large: at least 2x
  faster in every timed round, its slowest round faster than the best's fastest, and at least 500 ms saved per
  question (the numbers are settings). Every gap is measured against the best score, so speed changes only the pick,
  never what counts as "clearly worse".
- **Held-back questions.** 30% of my questions and of the LLM-written ones were set aside before any tuning and scored
  once on the checked keys (2026-10-25, the same picks as today). On them the picked setups were not clearly worse
  than the best; my 9 held-back questions were too few to separate any setups.
- **A judge that was checked, not trusted.** The AI judge (Gemini 4 Argon) agreed with my labels on 93% of answers for
  "faithful" and 88% for "correct" on the 60 answers it was chosen on. That is likely optimistic, so I labeled 20 new
  answers it had never seen, and froze the labels before looking at its verdicts: **faithful 20 of 20, correct 16 of
  20** (95% ranges 84–100% and 58–92%).
- **No hand-fixed generated keys.** When the question writer produces a bad answer key, the prompt or the checks are
  fixed and the question is written again, or it is rejected and counted. Its success rate is measured, not polished.

Where the numbers are weaker:

- **Small groups.** 20, 39 and 59 questions. Results are directional, not proof.
- **The answer keys** for FastAPI were marked by two AI labelers, reconciled, checked three times in full and reviewed
  by me. A strict re-check of 12 keys still found flaws in 6, which were fixed (2026-11-10).
- **The judge is lenient on correctness:** it called 3 of the 6 answers I graded "partly correct" fully correct.

## Built to run reliably

- **CI checks the numbers, not only the code.** Every push builds the Docker image and runs the unit tests, the
  question checks and a small SQuAD evaluation. If keyword search's known score there (26 of 28 found, MRR 0.88)
  changes, the build fails, so a grading bug can't quietly change every number.
- **Pinned versions.** Exact library versions, one Docker image, and the search and re-ranker models pinned to one
  version each, so a rerun gives the same scores (the final run matched the one before on every score, gap and pick).
- **Spending gates.** Full mode (written answers + the judge) prints a cost estimate first and refuses to start
  unless `spending.budget_usd` covers it; a run stopped by that limit or by an account refusal resumes and pays only
  for what is missing. The judge and pooling commands stop at a `--budget` limit. The question writer has no spending
  gate yet (a full build cost $11-20).
- **Every model call in the tool traced** (answers, judge, pooling, question writer), and every prompt a versioned
  file, so any answer or verdict can be followed back to the exact prompt and reply.
- **Settings checked before anything runs.** A wrong value in the config file stops the run at once with a message,
  not halfway through.
- **Results are never overwritten.** Each run writes a new dated folder; a half-written line left by a stopped run is
  skipped, not misread.
- **API keys stay local**: only in a git-ignored `.env`, never copied into the Docker image.

## How it works

![Architecture: four layers, interface, application with steps 0-5, data and delivery](site/architecture-layers.svg)

![The AI models: job, technique, reason, result and cost of each model, by step](site/architecture-models.svg)

How each model is prompted, the criteria it judges by, how it was tested and what didn't work:
[evaluation/MODELS.md](evaluation/MODELS.md). Under the hood, what talks to what and where it runs (C4 container view):
[site/architecture.svg](site/architecture.svg).

The live results page, built from the result files:

[![The live results page](site/screenshot.png)](https://rag-strategy-evaluator.netlify.app)

- **The main score:** is the answer inside the first 2,000 tokens returned? Top-k and MRR are reported too.
- **The question writer** writes test questions with answer keys for your documents: one model writes, a model from
  another company marks the answer positions, and code checks every quote against the file.

## Try it

**Quick start (about 4 minutes on a CPU, free):** the search comparison on the included FastAPI and SQuAD questions,
without the slow re-ranker. It gives the same scores and the same recommended setups as the full run.

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt      # Windows; .venv/bin/python on Mac/Linux
python -m evaluation.run --methods random BM25 bge-small hybrid
```

The full comparison, re-ranker included, is `python -m evaluation.run` (about 50 minutes on a CPU). What a run
writes: [examples/REPORT.md](examples/REPORT.md), the report of the final run.

**On your own documents:**

```
copy config.example.toml my.toml                                  # cp on Mac/Linux; then name your documents and questions
python -m evaluation.run --config my.toml                         # search scores only: free, local
python -m evaluation.run --config my.toml --mode full             # plus written answers and the judge (paid)
```

To leave out the re-ranker there, set `methods = ["random", "BM25", "bge-small", "hybrid"]` in the `[search]` section.
On Windows, clone into a short folder (for example `C:\projects`) or enable long paths: PyTorch, which the local
models need, has file paths longer than Windows' default limit of 260 characters.

Your questions file has one line per question with the answer's file and character positions (format and rules in
[evaluation/GRADING_RULES.md](evaluation/GRADING_RULES.md)). Results go to `results/<date>_<time>_<name>_<split>/`:
`REPORT.md` (a plain-language summary, including the questions the winning setup missed), CSV files and
`winning_config.toml`. Full mode needs API keys in a `.env` file. Without Python: `docker build -t rag-eval .` then
`docker run --rm rag-eval python -m evaluation.run`.

## Limits

- **Several-piece questions** (lists, comparisons, chains across pages) are mostly missed by every setup tested.
- **The question writer** works for questions answered from one page: in an independent review by an AI agent, 79% of
  its 97 questions were usable with no hand fixes, and 90% of those answerable from one file. Its 19 questions whose
  pieces sit in several files were 37% usable, and a separate path built for several-page questions stayed below the
  70% bar, so its questions are not scored.
- **Your own answer keys are checked mechanically only**: each position must cut exactly the quoted text, but nothing
  checks that the key is right.
- **Written answers were graded against the keys as of 2026-11-09**; 5 of the 75 questions had their keys tightened the
  next day and were not re-graded.
- **One held-back answer key (fa-022) was tightened on 2026-11-10**, after the held-back questions were scored; they
  were not scored again, so the held-back set stays untouched.
- **Formats:** Markdown and plain text only (no PDF yet). One embedding model (bge-small). Speeds are measured on one
  CPU.
- **The spending limit applies per run**, so resuming a stopped run can spend it again.
- **Yes/No questions** are counted by the first word of their answer key, so a mixed answer counts as Yes (this feeds
  a count in REPORT.md, not a score).

## Strategies not tested, and why

- **GraphRAG** (a knowledge graph over the documents): it wins on questions about the whole collection and long
  chains, which these test sets don't have, at a far higher indexing cost
  ([GraphRAG-Bench](https://arxiv.org/abs/2506.05690)).
- **Agentic retrieval** and **a second embedding model**: planned, moved to after the cohort to leave the last week
  for presentation.
- **Parent-child** (search small pieces, return the whole section): skipped, since structure chunks already keep a
  section's pieces together.
- **Contextual retrieval** (an AI-written note on each chunk): moved out on the coach's advice; the question writer
  took its place, because without test questions most users can't run the tool at all.
- **Overlap variants, query decomposition, splitting code names for keyword search, code kept in separate files, and
  an AutoRAG comparison**: left out when the strategy list was locked (2026-10-24), to measure fewer strategies well.
- **A question router** (a different strategy per kind of question): parked; question kinds are used to split the
  results, not to route.

## Future features

- Search for several-piece questions: a larger budget, returning whole sections (parent-child), splitting the question
  into sub-searches, diversity in re-ranking, and agentic retrieval (search, read, search again for what is missing).
- "Check my keys": run the question writer's content checks on your own questions file and list suspicious keys.
- A second labeler on a sample of answer keys, with agreement reported.
- PDF input, then Word and HTML.
- A second embedding model (an API model that reads long chunks, or one trained on code).
- A cheaper judge, tested on the same labels.
- A third document set (HR policy pages) as a test on documents the tool was never tuned on.
- Your own questions as examples for the question writer.

## What's here

| Path | What it is |
|---|---|
| `config.example.toml` | Every setting of a run, commented. Copy it for your own documents. |
| `evaluation/run.py` | The one command: chunk, search, grade, recommend; writes REPORT.md, CSVs and `winning_config.toml`. |
| `evaluation/parse.py`, `chunker.py`, `search.py` | Parsing into typed pieces, the three chunkings, the five searches. |
| `evaluation/grader.py`, `tokens.py`, `splits.py` | Grading against answer positions, token counting for the budget, the dev/holdout split. |
| `evaluation/answers.py`, `judge.py`, `answer_scores.py`, `full.py` | Written answers, the AI judge, answer scores per setup, full mode. |
| `evaluation/label.py`, `label_page.html` | A local page for hand-labeling answers, blind to the setup. |
| `evaluation/writer/`, `pool.py` | The question writer, and pooling of answer places across setups. |
| `evaluation/site.py`, `readme_charts.py`, `site/` | The results page, this README's charts and the three architecture diagrams. |
| `evaluation/check_questions.py` | Checks every question against the grading rules. |
| `evaluation/writer/key_test.py`, `jev_scan.py`, `jev_sufficient.py`, `wording_measure.py`, `exam.py`; `evaluation/word_overlap.py`, `rare_word_check.py` | The measurement scripts behind the numbers in the decision log (copy finding, JEV's filter, the wording gate, word overlap, rare words). |
| `evaluation/MODELS.md` | How each model is used: prompts, techniques, criteria, tests, costs, what didn't work. |
| `evaluation/GRADING_RULES.md`, `DATA_NOTES.md` | How answers are graded and labeled; what is in the test sets and how they were checked. |
| `evaluation/fastapi/`, `evaluation/squad/` | The two document sets, their questions, and the answer labels; `evaluation/fastapi/generated/questions_full.jsonl` is the tool-written set. |
| `examples/REPORT.md` | The report of the final search run, so you can see the output without running anything. |
| `prompts/` | Every prompt sent to a model, as versioned files. |
| `tests/`, `Dockerfile`, `ci/`, `.github/workflows/` | Unit tests; CI runs them, the question checks and a small evaluation with a number check on every push. |
| `docs/DECISIONS.md` | The key decisions (considered, why, cost, what didn't work), the plan and where things stand. |
| `docs/DECISION_LOG_FULL.md` | Every dated decision: who decided, why, and what it replaced. |

Reproduce the numbers above: `python -m evaluation.run` (about 50 minutes on a CPU with re-ranking), then
`python -m evaluation.readme_charts --search results/<run>_dev --answers results/<run>_answer_scores`. `results/` is not
pushed; the answer scores need the paid full mode.

## Related work and license

[AutoRAG](https://github.com/Marker-Inc-Korea/AutoRAG) also compares RAG setups automatically; this project is a
from-scratch harness and a comparison study.

The code is MIT-licensed ([LICENSE](LICENSE)). SQuAD v2 and the Wikipedia text are licensed CC BY-SA 4.0; the FastAPI
docs are MIT ([evaluation/fastapi/LICENSE](evaluation/fastapi/LICENSE)).
