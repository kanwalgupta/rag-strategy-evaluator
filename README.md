# RAG Strategy Evaluator

**Which way of cutting and searching your documents actually finds the answers?** This tool measures it instead of
guessing.

**Live results page:** https://rag-strategy-evaluator.netlify.app

**Who it's for:** engineers building a RAG system (an AI that answers questions from a company's own documents) who
have to choose how to cut the documents and how to search them.

**The problem.** Those choices are usually made by gut feel or a tutorial's defaults: 500-token chunks, embeddings,
maybe hybrid. But the right setup depends on the documents and on the kind of question. On the FastAPI docs, keyword
search on 500-token chunks, a common default, found 14 to 20 points fewer answers than the best setup, while on SQuAD's
own Wikipedia questions 11 of 12 setups find 93% or more. A wrong choice is silent: the AI still answers, just from the wrong text. So the choice
has to be measured on your own documents, with numbers you can trust.

**What it does.** You give it a folder of documents and a set of test questions whose answers are marked in the documents (file +
character positions). It cuts the documents three ways, searches them five ways, and checks for every question whether
the answer is in the text the search hands over. Out comes a ranked table per question group, a recommended setup, and
a `winning_config.toml` you can copy into your RAG system. Optionally it also has an AI write answers from each setup
and an AI judge grade them, and it can write test questions for your documents itself.

It compares and recommends; it does not build your RAG. [AutoRAG](https://github.com/Marker-Inc-Korea/AutoRAG) does
something similar; this is a from-scratch harness and a comparison study, built in Marina Wyss's Launchpad Build
Cohort (Oct–Nov 2026). The key decisions, with what else was considered, the cost and what didn't work, are in
[docs/DECISIONS.md](docs/DECISIONS.md); every dated decision is in [docs/DECISION_LOG_FULL.md](docs/DECISION_LOG_FULL.md).

## How it works

![Architecture: five layers, steps 0-5, the models with their job, technique, reason and result, and the guardrails](site/architecture-layers.svg)

How each model is prompted, the criteria it judges by, how it was tested and what didn't work:
[evaluation/MODELS.md](evaluation/MODELS.md). Under the hood, what talks to what and where it runs (C4 container view):
[site/architecture.svg](site/architecture.svg).

The live results page, built from the result files:

[![The live results page](site/screenshot.png)](https://rag-strategy-evaluator.netlify.app)

- **The main score:** is the answer inside the first 2,000 tokens returned? Every chunk size gets the same amount of
  text, so big and small chunks are compared fairly. Top-k and MRR are reported too.
- **The winner rule:** the best score wins, and an exact tie goes to the higher MRR. A setup whose gap to the best
  could be luck wins instead only when the speed difference is real and large: at least 2x faster in every timed round,
  its slowest round faster than the best's fastest, and at least 500 ms saved per question (the numbers are settings).
  Every gap is measured against the best score, so speed changes only the pick, never what counts as "clearly worse".
- **Everything that counts is plain Python with unit tests** (612 tests; a few more test files need the question writer's extra packages). AI models only write answers, judge them,
  and write test questions; they never compute a score.

## What I found

Tested on two document sets: 98 pages of the FastAPI documentation (code, lists, tip boxes) with 107 hand-checked
questions plus a set written by the tool itself, and 32 Wikipedia articles from SQuAD as a grading check.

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
  only (LLM-written questions, 500-token chunks: 67% to 77%), at about 8.6 s per question against 33 ms. Where it
  ties, the speed rule recommends the faster setup.
- **Questions that need several pieces are the open problem.** Of my 10 one-place questions, the best setup found all
  10. Of my 10 several-piece questions it found 3. None of the 12 setups found the other 7; in a test with a 4x larger
  budget, some setup found 4 of them. Stated as a limit below, with the techniques to try next.
- **Good search gives good answers.** When the 675 written answers were graded, the setups that search best also
  answer best:

![Good answers per setup](site/charts/answers.svg)

The best setups give a faithful and correct answer 61% of the time; two setups are clearly worse. These shares are
probably somewhat generous: the judge is lenient on correctness (next section).

## How far to trust the numbers

- **Small groups.** 20, 39 and 59 questions. Every gap comes with a 95% range, and a gap whose range includes zero is
  called "could be luck", not a win. Results are directional, not proof.
- **Held-back questions.** 30% of my questions and of the LLM-written ones were set aside before any tuning and scored
  once on the checked keys (2026-10-25, the same picks as today). On them the picked setups were not clearly worse than the best; my 9
  held-back questions were too few to separate any setups.
- **The answer keys** for FastAPI were marked by two AI labelers, reconciled, checked three times in full and reviewed
  by me. A strict
  re-check of 12 keys still found flaws in 6, which were fixed (2026-11-10).
- **The AI judge** (Gemini 4 Argon) agreed with my labels on 93% of answers for "faithful" and 88% for "correct" on
  the 60 answers it was chosen on. That is likely optimistic, so I labeled 20 new answers it had never seen, and froze
  the labels before looking at the judge's verdicts: **faithful 20 of 20, correct 16 of 20** (95% ranges 84–100% and
  58–92%). The judge is lenient on correctness: it called 3 of the 6 answers I graded "partly correct" fully correct.

## Try it on your own documents

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt      # Windows; .venv/bin/python on Mac/Linux
copy config.example.toml my.toml                                  # cp on Mac/Linux; then name your documents and questions
python -m evaluation.run --config my.toml                         # search scores only: free, local
python -m evaluation.run --config my.toml --mode full             # plus written answers and the judge (paid)
```

On Windows, clone into a short folder (for example `C:\projects`) or enable long paths: PyTorch, which the local
models need, has file paths longer than Windows' default limit of 260 characters.

Your questions file has one line per question with the answer's file and character positions (format and rules in
[evaluation/GRADING_RULES.md](evaluation/GRADING_RULES.md)). Results go to `results/<date>_<time>_<name>_<split>/`: `REPORT.md` (a
plain-language summary, including the questions the winning setup missed), CSV files and `winning_config.toml`. Full
mode needs API keys in a `.env` file, prints a cost estimate first and refuses to start unless `spending.budget_usd`
covers it. Without Python: `docker build -t rag-eval .` then `docker run --rm rag-eval python -m evaluation.run`.

## Limits

- **Several-piece questions** (lists, comparisons, chains across pages) are mostly missed by every setup tested.
- **The question writer** works for one-page questions (79% usable in a fresh review). Questions needing several pages
  stay below the 70% bar and are not in the scored sets.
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
| `evaluation/site.py`, `readme_charts.py`, `site/` | The results page, this README's charts and the two architecture diagrams. |
| `evaluation/check_questions.py` | Checks every question against the grading rules. |
| `evaluation/writer/key_test.py`, `jev_scan.py`, `jev_sufficient.py`, `wording_measure.py`, `exam.py`; `evaluation/word_overlap.py`, `rare_word_check.py` | The measurement scripts behind the numbers in the decision log (copy finding, JEV's filter, the wording gate, word overlap, rare words). |
| `evaluation/MODELS.md` | How each model is used: prompts, techniques, criteria, tests, costs, what didn't work. |
| `evaluation/GRADING_RULES.md`, `DATA_NOTES.md` | How answers are graded and labeled; what is in the test sets and how they were checked. |
| `evaluation/fastapi/`, `evaluation/squad/` | The two document sets, their questions, and the answer labels. |
| `prompts/` | Every prompt sent to a model, as versioned files. |
| `tests/`, `Dockerfile`, `.github/workflows/` | Unit tests; CI runs them, the question checks and a small evaluation on every push. |
| `docs/DECISIONS.md` | The key decisions (considered, why, cost, what didn't work), the plan and where things stand. |
| `docs/DECISION_LOG_FULL.md` | Every dated decision: who decided, why, and what it replaced. |

Reproduce the numbers above: `python -m evaluation.run` (about 50 minutes on a CPU with re-ranking), then
`python -m evaluation.readme_charts --search results/<run>_dev --answers results/<run>_answer_scores`. `results/` is not
pushed. SQuAD v2 and the Wikipedia text are licensed CC BY-SA 4.0; the FastAPI docs are MIT
([evaluation/fastapi/LICENSE](evaluation/fastapi/LICENSE)).
