> Example output: the REPORT.md of the final search run (`results/2026-11-16_210400_dev`, `python -m evaluation.run`), copied unchanged below this note.

# Retrieval results (dev questions, 2026-11-16 21:04)

## How to read this

Each question has its answer marked in the documents. A search method returns a ranked list of text chunks; the
question counts as **found** when the returned text holds at least half of the marked answer.

- **Found within budget** (the main score): the share of questions whose answer is inside the first 2000 tokens of
  search results, about what an AI answer-writer would read. Every chunking gets the same amount of text, so big and
  small chunks are compared fairly.
- **Top 5**: the share of questions whose answer is in the first 5 chunks.
- **MRR**: how high the answer sits on average: 1.00 = always first, 0.50 = second on average, 0 = never in the top 10.
- **Gap to best [range]**: how far behind the best-scoring setup, in the main score. The range is where the gap would
  likely fall with a different set of similar questions (95% paired bootstrap). A range that includes 0 means the
  gap could be luck: **not clearly worse**. That is not the same as "as good".
- **Won / lost**: questions this setup found within the budget and the best-scoring setup didn't, and the other way round.
- **Recommended**: the setup with the best main score (then higher MRR, then faster). One exception: a setup not
  clearly worse that is at least 2x faster in every timed round (its slowest round below the best's fastest)
  and saves at least 500 ms per question is recommended instead; the gaps are still measured against the best score.
- **Speed**: the median search time across 5 timed rounds after a discarded warm-up round, with the fastest and
  slowest round in brackets. Re-ranking takes seconds per question, so it is timed in one round (after a warm-up call).
- **Cheaper alternative**: a setup not clearly worse than the recommended one and at least twice as fast in every
  round. Information only. Search speeds here are a few to ~100 ms, small next to an AI writing an answer (seconds);
  re-ranking takes seconds itself.
  All methods run locally, cost $0.
- **Where the answer sits**: the document element holding the marked answer (text, code, list, table, box);
  **mixed** = an answer whose pieces sit in different element types, e.g. a sentence and a code block.

Top 5 and MRR count chunks, not text, so they favour big chunks (5 big chunks hold more text than 5 small ones);
that is why the main score is the budget. Unanswerable questions (no answer in the documents) are not scored here;
they are graded when answers are written. Groups are small, so results are directional, not proof.


## SQuAD: grading check, not used to pick a strategy

These rows show the grading behaves as expected and how the person who wrote a question changes the scores; the strategy comparison comes from the other corpus.

| Questions | Chunking | Search | Found within budget | Top 5 | MRR |
|---|---|---|---|---|---|
| SQuAD (28) | 500-token chunks | keyword (BM25) | 93% | 96% | 0.88 |
| SQuAD (28) | 500-token chunks | meaning (bge-small) | 75% | 79% | 0.65 |
| SQuAD (28) | 500-token chunks | hybrid (keyword + meaning) | 100% | 100% | 0.89 |
| SQuAD (28) | 500-token chunks | hybrid + re-ranker | 93% | 93% | 0.81 |
| SQuAD (28) | 200-token chunks | keyword (BM25) | 93% | 89% | 0.82 |
| SQuAD (28) | 200-token chunks | meaning (bge-small) | 93% | 89% | 0.72 |
| SQuAD (28) | 200-token chunks | hybrid (keyword + meaning) | 93% | 93% | 0.82 |
| SQuAD (28) | 200-token chunks | hybrid + re-ranker | 96% | 93% | 0.74 |
| SQuAD (28) | structure chunks | keyword (BM25) | 93% | 93% | 0.87 |
| SQuAD (28) | structure chunks | meaning (bge-small) | 96% | 89% | 0.87 |
| SQuAD (28) | structure chunks | hybrid (keyword + meaning) | 100% | 93% | 0.88 |
| SQuAD (28) | structure chunks | hybrid + re-ranker | 100% | 89% | 0.73 |
| hand-written (8) | 500-token chunks | keyword (BM25) | 62% | 88% | 0.45 |
| hand-written (8) | 500-token chunks | meaning (bge-small) | 100% | 100% | 0.79 |
| hand-written (8) | 500-token chunks | hybrid (keyword + meaning) | 100% | 100% | 0.61 |
| hand-written (8) | 500-token chunks | hybrid + re-ranker | 75% | 75% | 0.46 |
| hand-written (8) | 200-token chunks | keyword (BM25) | 100% | 62% | 0.45 |
| hand-written (8) | 200-token chunks | meaning (bge-small) | 100% | 100% | 0.63 |
| hand-written (8) | 200-token chunks | hybrid (keyword + meaning) | 100% | 100% | 0.53 |
| hand-written (8) | 200-token chunks | hybrid + re-ranker | 88% | 75% | 0.54 |
| hand-written (8) | structure chunks | keyword (BM25) | 75% | 62% | 0.39 |
| hand-written (8) | structure chunks | meaning (bge-small) | 100% | 100% | 0.92 |
| hand-written (8) | structure chunks | hybrid (keyword + meaning) | 100% | 75% | 0.51 |
| hand-written (8) | structure chunks | hybrid + re-ranker | 100% | 100% | 0.62 |
| edge-case (10) | 500-token chunks | keyword (BM25) | 100% | 100% | 0.63 |
| edge-case (10) | 500-token chunks | meaning (bge-small) | 100% | 100% | 0.73 |
| edge-case (10) | 500-token chunks | hybrid (keyword + meaning) | 100% | 100% | 0.83 |
| edge-case (10) | 500-token chunks | hybrid + re-ranker | 90% | 90% | 0.63 |
| edge-case (10) | 200-token chunks | keyword (BM25) | 90% | 70% | 0.45 |
| edge-case (10) | 200-token chunks | meaning (bge-small) | 100% | 90% | 0.80 |
| edge-case (10) | 200-token chunks | hybrid (keyword + meaning) | 90% | 90% | 0.65 |
| edge-case (10) | 200-token chunks | hybrid + re-ranker | 90% | 90% | 0.70 |
| edge-case (10) | structure chunks | keyword (BM25) | 90% | 60% | 0.47 |
| edge-case (10) | structure chunks | meaning (bge-small) | 100% | 90% | 0.79 |
| edge-case (10) | structure chunks | hybrid (keyword + meaning) | 90% | 80% | 0.64 |
| edge-case (10) | structure chunks | hybrid + re-ranker | 90% | 80% | 0.67 |

## FastAPI docs: hand-written questions (20 answerable, 8 unanswerable not scored; one question = 5.0 points)

**Recommended: structure chunks + meaning (bge-small).** Found within budget for 65% of questions, MRR 0.36, 20 ms per question. 10 other setups not clearly worse than the best score (can't be told apart from it on these questions); 1 clearly worse. Cheaper alternative: 200-token chunks + keyword (BM25), 55% (10 points behind), 2x faster or more in every round; not clearly worse here, not proven as good. Cheaper alternative: structure chunks + keyword (BM25), 55% (10 points behind), 3x faster or more in every round; not clearly worse here, not proven as good.

| Chunking | Search | Found within budget | Top 5 | MRR | Speed | Won / lost vs best | Gap to best [range] | Verdict |
|---|---|---|---|---|---|---|---|---|
| structure chunks | meaning (bge-small) | 65% | 45% | 0.36 | 20 ms (20-20) | - | +0.00 [+0.00, +0.00] | **recommended** |
| 500-token chunks | hybrid + re-ranker | 60% | 60% | 0.45 | 7081 ms (7081-7081) | 0 / 1 | +0.05 [+0.00, +0.15] | not clearly worse |
| 500-token chunks | meaning (bge-small) | 60% | 60% | 0.41 | 18 ms (18-18) | 0 / 1 | +0.05 [+0.00, +0.15] | not clearly worse |
| structure chunks | hybrid + re-ranker | 60% | 50% | 0.34 | 6967 ms (6967-6967) | 0 / 1 | +0.05 [+0.00, +0.15] | not clearly worse |
| 200-token chunks | meaning (bge-small) | 60% | 50% | 0.30 | 18 ms (18-20) | 0 / 1 | +0.05 [+0.00, +0.15] | not clearly worse |
| structure chunks | hybrid (keyword + meaning) | 60% | 40% | 0.27 | 27 ms (26-27) | 0 / 1 | +0.05 [+0.00, +0.15] | not clearly worse |
| 200-token chunks | hybrid (keyword + meaning) | 55% | 40% | 0.32 | 26 ms (25-28) | 0 / 2 | +0.10 [+0.00, +0.25] | not clearly worse |
| 200-token chunks | hybrid + re-ranker | 55% | 45% | 0.29 | 3217 ms (3217-3217) | 0 / 2 | +0.10 [+0.00, +0.25] | not clearly worse |
| 200-token chunks | keyword (BM25) | 55% | 30% | 0.27 | 8 ms (7-8) | 0 / 2 | +0.10 [+0.00, +0.25] | not clearly worse, cheaper |
| structure chunks | keyword (BM25) | 55% | 40% | 0.23 | 7 ms (6-7) | 0 / 2 | +0.10 [+0.00, +0.25] | not clearly worse, cheaper |
| 500-token chunks | hybrid (keyword + meaning) | 50% | 50% | 0.39 | 22 ms (21-22) | 0 / 3 | +0.15 [+0.00, +0.30] | not clearly worse |
| 500-token chunks | keyword (BM25) | 45% | 45% | 0.33 | 4 ms (4-4) | 0 / 4 | +0.20 [+0.05, +0.40] | worse |

Where the recommended setup does best and worst (found within budget; groups under 5 questions are examples, too few to compare):

- answer = several pieces (10 questions): 30%
- where = mixed (14 questions): 50%
- tag = partly-answerable (6 questions): 83%
- answer = one place (10 questions): 100%
- kind = fact (5 questions): 100%
- where = text (5 questions): 100%
- kind = comparison: 0 of 2 (too few to compare)
- kind = list: 0 of 4 (too few to compare)
- kind = chained: 1 of 2 (too few to compare)
- kind = how-to: 3 of 3 (too few to compare)
- kind = why: 1 of 1 (too few to compare)
- kind = yes/no: 3 of 3 (too few to compare)
- where = code: 1 of 1 (too few to compare)

Questions the recommended setup missed (7 of 20: not found within the budget; per_question.csv has every setup's result for each question):

- fa-002: How is FastAPI different from other Python language frameworks like Django, what advantages does it offer? (kind: comparison; answer in: mixed; files: alternatives.md, index.md, benchmarks.md)
- fa-013: In the receive body from PUT request examples, how does the Pydantic approach help? (kind: list; answer in: mixed; files: index.md)
- fa-016: How is websockets different from the traditional API endpoints and what is use case? (kind: comparison; answer in: mixed; files: advanced__websockets.md)
- fa-019: Explain the structure of a basic FastAPI application. (kind: list; answer in: mixed; files: tutorial__first-steps.md)
- fa-020: What is the use of using models in FastAPI, are they for any other use other than being advantageous for readability? (kind: list; answer in: mixed; files: index.md, tutorial__body.md, features.md, tutorial__response-model.md)
- fa-021: What is the use of @ symbol when defining router? (kind: chained; answer in: mixed; files: tutorial__first-steps.md, tutorial__bigger-applications.md)
- fa-038: What types of authentication can we implement in FastAPI, against what types of attacks? (kind: list; answer in: mixed; files: tutorial__security__index.md, advanced__security__http-basic-auth.md, tutorial__security__oauth2-jwt.md, tutorial__security__simple-oauth2.md, tutorial__security__first-steps.md)

## FastAPI docs: llm-written questions (39 answerable, 8 unanswerable not scored; one question = 2.6 points)

**Recommended: structure chunks + hybrid (keyword + meaning).** Found within budget for 79% of questions, MRR 0.53, 27 ms per question. 6 other setups not clearly worse than the best score (can't be told apart from it on these questions); 5 clearly worse. Speed decided: structure chunks + hybrid + re-ranker scored 79% (MRR 0.59), a gap that could be luck, at 6967 ms per question, so the much faster setup is recommended.

| Chunking | Search | Found within budget | Top 5 | MRR | Speed | Won / lost vs best | Gap to best [range] | Verdict |
|---|---|---|---|---|---|---|---|---|
| structure chunks | hybrid + re-ranker | 79% | 74% | 0.59 | 6967 ms (6967-6967) | - | +0.00 [+0.00, +0.00] | not clearly worse |
| structure chunks | hybrid (keyword + meaning) | 79% | 72% | 0.53 | 27 ms (26-27) | 0 / 0 | +0.00 [+0.00, +0.00] | **recommended** |
| structure chunks | meaning (bge-small) | 79% | 74% | 0.47 | 20 ms (20-20) | 1 / 1 | +0.00 [-0.08, +0.08] | not clearly worse |
| 500-token chunks | hybrid + re-ranker | 77% | 77% | 0.55 | 7081 ms (7081-7081) | 1 / 2 | +0.03 [-0.05, +0.10] | not clearly worse |
| 200-token chunks | meaning (bge-small) | 74% | 56% | 0.45 | 18 ms (18-20) | 2 / 4 | +0.05 [-0.08, +0.18] | not clearly worse |
| 200-token chunks | hybrid + re-ranker | 72% | 62% | 0.47 | 3217 ms (3217-3217) | 1 / 4 | +0.08 [-0.03, +0.18] | not clearly worse |
| 500-token chunks | hybrid (keyword + meaning) | 67% | 67% | 0.50 | 22 ms (21-22) | 1 / 6 | +0.13 [+0.00, +0.26] | not clearly worse |
| 200-token chunks | hybrid (keyword + meaning) | 67% | 59% | 0.47 | 26 ms (25-28) | 0 / 5 | +0.13 [+0.03, +0.23] | worse |
| 500-token chunks | meaning (bge-small) | 62% | 59% | 0.45 | 18 ms (18-18) | 2 / 9 | +0.18 [+0.03, +0.33] | worse |
| 500-token chunks | keyword (BM25) | 62% | 62% | 0.38 | 4 ms (4-4) | 1 / 8 | +0.18 [+0.05, +0.31] | worse |
| structure chunks | keyword (BM25) | 59% | 51% | 0.36 | 7 ms (6-7) | 0 / 8 | +0.21 [+0.08, +0.33] | worse |
| 200-token chunks | keyword (BM25) | 59% | 49% | 0.33 | 8 ms (7-8) | 0 / 8 | +0.21 [+0.10, +0.33] | worse |

Where the recommended setup does best and worst (found within budget; groups under 5 questions are examples, too few to compare):

- answer = several pieces (15 questions): 67%
- tag = paraphrase (10 questions): 70%
- kind = how-to (14 questions): 71%
- tag = partly-answerable (7 questions): 71%
- where = mixed (18 questions): 72%
- kind = exact term (5 questions): 80%
- where = text (12 questions): 83%
- answer = one place (24 questions): 88%
- kind = yes/no (7 questions): 100%
- where = box (5 questions): 100%
- kind = comparison: 1 of 2 (too few to compare)
- kind = list: 2 of 4 (too few to compare)
- where = code: 2 of 3 (too few to compare)
- tag = exclusion: 3 of 4 (too few to compare)
- kind = chained: 2 of 2 (too few to compare)
- kind = fact: 4 of 4 (too few to compare)
- kind = why: 1 of 1 (too few to compare)
- tag = chronology: 3 of 3 (too few to compare)
- where = list: 1 of 1 (too few to compare)

Questions the recommended setup missed (8 of 39: not found within the budget; per_question.csv has every setup's result for each question):

- fa-041: How can I stop users from sending a really long search text in the URL? (kind: how-to; answer in: mixed; files: tutorial__query-params-str-validations.md)
- fa-042: How do I let a path value be only one of a few fixed choices, like a dropdown? (kind: how-to; answer in: mixed; files: tutorial__path-params.md)
- fa-049: What is the difference between PUT and PATCH in FastAPI, and which one wipes the fields I didn't send? (kind: comparison; answer in: text; files: tutorial__body-updates.md)
- fa-053: How do I send the welcome email after the user already got the reply, so they don't wait for it? (kind: how-to; answer in: mixed; files: tutorial__background-tasks.md)
- fa-063: Our React app runs in the browser on another port and calls our FastAPI. Which settings does CORSMiddleware take, and what is the default value of each? (kind: list; answer in: mixed; files: tutorial__cors.md)
- fa-076: Apart from query parameters, which other kinds of parameters can I group into one Pydantic model? (kind: list; answer in: mixed; files: tutorial__header-param-models.md, tutorial__query-param-models.md, tutorial__cookie-param-models.md, tutorial__request-form-models.md)
- fa-083: How do I build a WebSocket chat for many users, and how do I scale it across several servers? (kind: how-to; answer in: code; files: advanced__websockets.md)
- fa-106: There is some flag to keep an endpoint out of the Swagger docs but still working, what is that parameter called exactly? (kind: exact term; answer in: text; files: advanced__path-operation-advanced-configuration.md)

## fastapi-written: tool-written questions (59 answerable, 9 unanswerable not scored; one question = 1.7 points)

**Recommended: structure chunks + hybrid (keyword + meaning).** Found within budget for 78% of questions, MRR 0.59, 24 ms per question. 5 other setups not clearly worse than the best score (can't be told apart from it on these questions); 6 clearly worse.

| Chunking | Search | Found within budget | Top 5 | MRR | Speed | Won / lost vs best | Gap to best [range] | Verdict |
|---|---|---|---|---|---|---|---|---|
| structure chunks | hybrid (keyword + meaning) | 78% | 71% | 0.59 | 24 ms (23-26) | - | +0.00 [+0.00, +0.00] | **recommended** |
| structure chunks | meaning (bge-small) | 76% | 68% | 0.54 | 19 ms (18-20) | 2 / 3 | +0.02 [-0.05, +0.08] | not clearly worse |
| structure chunks | hybrid + re-ranker | 75% | 71% | 0.61 | 6793 ms (6793-6793) | 0 / 2 | +0.03 [+0.00, +0.08] | not clearly worse |
| 200-token chunks | hybrid + re-ranker | 75% | 66% | 0.51 | 3122 ms (3122-3122) | 2 / 4 | +0.03 [-0.05, +0.12] | not clearly worse |
| 200-token chunks | hybrid (keyword + meaning) | 75% | 63% | 0.44 | 27 ms (26-28) | 2 / 4 | +0.03 [-0.05, +0.12] | not clearly worse |
| 500-token chunks | hybrid + re-ranker | 73% | 73% | 0.62 | 6925 ms (6925-6925) | 2 / 5 | +0.05 [-0.03, +0.14] | not clearly worse |
| structure chunks | keyword (BM25) | 68% | 61% | 0.49 | 5 ms (5-6) | 0 / 6 | +0.10 [+0.03, +0.19] | worse |
| 500-token chunks | hybrid (keyword + meaning) | 66% | 64% | 0.56 | 24 ms (23-31) | 0 / 7 | +0.12 [+0.05, +0.20] | worse |
| 200-token chunks | keyword (BM25) | 66% | 53% | 0.43 | 7 ms (7-7) | 0 / 7 | +0.12 [+0.03, +0.20] | worse |
| 500-token chunks | keyword (BM25) | 64% | 63% | 0.52 | 4 ms (3-4) | 1 / 9 | +0.14 [+0.03, +0.24] | worse |
| 500-token chunks | meaning (bge-small) | 64% | 63% | 0.47 | 21 ms (20-26) | 1 / 9 | +0.14 [+0.03, +0.24] | worse |
| 200-token chunks | meaning (bge-small) | 63% | 47% | 0.36 | 19 ms (19-21) | 1 / 10 | +0.15 [+0.05, +0.25] | worse |

Where the recommended setup does best and worst (found within budget; groups under 5 questions are examples, too few to compare):

- kind = list (5 questions): 40%
- where = mixed (20 questions): 60%
- answer = several pieces (31 questions): 61%
- kind = how-to (20 questions): 70%
- where = code (9 questions): 78%
- kind = fact (5 questions): 80%
- tag = exclusion (5 questions): 80%
- kind = why (7 questions): 86%
- where = text (25 questions): 88%
- answer = one place (28 questions): 96%
- kind = comparison (6 questions): 100%
- kind = yes/no (9 questions): 100%
- kind = chained: 1 of 3 (too few to compare)
- tag = paraphrase: 2 of 4 (too few to compare)
- tag = partly-answerable: 3 of 4 (too few to compare)
- kind = exact term: 4 of 4 (too few to compare)
- where = box: 4 of 4 (too few to compare)
- where = list: 1 of 1 (too few to compare)

Questions the recommended setup missed (13 of 59: not found within the budget; per_question.csv has every setup's result for each question):

- qw-039: How can I configure FastAPI documentation interfaces? (kind: how-to; answer in: mixed; files: advanced__behind-a-proxy.md, advanced__path-operation-advanced-configuration.md, index.md, tutorial__first-steps.md, tutorial__metadata.md, tutorial__path-params.md, tutorial__query-params-str-validations.md)
- qw-047: How do I start FastAPI locally and send API requests interactively without writing client code? (kind: chained; answer in: mixed; files: advanced__openapi-callbacks.md, advanced__openapi-webhooks.md, advanced__sub-applications.md, advanced__websockets.md, fastapi-cli.md, index.md, tutorial__bigger-applications.md, tutorial__first-steps.md, tutorial__index.md, tutorial__path-params.md, tutorial__security__first-steps.md, tutorial__security__oauth2-jwt.md, tutorial__security__simple-oauth2.md, tutorial__sql-databases.md, virtual-environments.md)
- qw-048: How do I start my app locally and check how the external API for my callback should look? (kind: chained; answer in: mixed; files: advanced__openapi-callbacks.md, advanced__openapi-webhooks.md, advanced__sub-applications.md, advanced__websockets.md, index.md, tutorial__bigger-applications.md, tutorial__first-steps.md, tutorial__index.md, tutorial__security__first-steps.md, tutorial__sql-databases.md, virtual-environments.md)
- qw-052: What can serve as dependencies, and how do mixed synchronous and asynchronous sub-dependencies execute? (kind: list; answer in: text; files: advanced__advanced-dependencies.md, async.md, tutorial__dependencies__classes-as-dependencies.md)
- qw-055: What ASGI middleware options are available? (kind: list; answer in: mixed; files: advanced__middleware.md, advanced__wsgi.md, tutorial__cors.md)
- qw-056: What benefits do Pydantic models provide when developing with FastAPI? (kind: list; answer in: mixed; files: advanced__custom-response.md, advanced__dataclasses.md, advanced__generate-clients.md, advanced__response-directly.md, advanced__security__oauth2-scopes.md, alternatives.md, features.md, python-types.md, tutorial__body-multiple-params.md, tutorial__body-nested-models.md, tutorial__body.md, tutorial__cookie-param-models.md, tutorial__extra-models.md, tutorial__path-params.md, tutorial__response-model.md, tutorial__server-sent-events.md, tutorial__sql-databases.md, tutorial__stream-json-lines.md)
- qw-059: What do Python type declarations provide in FastAPI? (kind: fact; answer in: mixed; files: advanced__using-request-directly.md, alternatives.md, index.md, python-types.md, tutorial__body-nested-models.md, tutorial__body.md, tutorial__dependencies__classes-as-dependencies.md, tutorial__extra-data-types.md, tutorial__path-params.md, tutorial__query-params-str-validations.md, tutorial__query-params.md, tutorial__response-model.md, tutorial__sql-databases.md, tutorial__stream-json-lines.md)
- qw-060: How does FastAPI keep SSE streams working reliably? (kind: how-to; answer in: mixed; files: advanced__custom-response.md, tutorial__server-sent-events.md)
- qw-061: How does HTTP Basic authentication integrate with FastAPI path operations, and what does it provide? (kind: how-to; answer in: mixed; files: advanced__security__http-basic-auth.md, tutorial__security__index.md)
- qw-064: Why might using dictionaries make development tools less helpful? (kind: why; answer in: text; files: tutorial__dependencies__classes-as-dependencies.md)
- qw-065: how to sign into interactive API docs (kind: how-to; answer in: text; files: tutorial__security__first-steps.md, tutorial__security__oauth2-jwt.md, tutorial__security__simple-oauth2.md)
- qw-079: How can I add calculated fields to a model dictionary without using model_copy()? (kind: how-to; answer in: code; files: tutorial__body.md)
- qw-089: How does /users/me ensure only active users reach the endpoint, and what latency does that dependency chain add? (kind: how-to; answer in: code; files: advanced__security__oauth2-scopes.md, tutorial__security__oauth2-jwt.md, tutorial__security__simple-oauth2.md)
