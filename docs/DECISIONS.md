# DECISIONS — the key calls, the plan and where things stand

This file is the source of truth for the project's decisions. It opens with the big calls in interview form, then the plan, where things stand, the coach's answers and the open items. Every dated decision (who decided, why, and what it replaced) is in the full log, [docs/DECISION_LOG_FULL.md](DECISION_LOG_FULL.md); new entries are added there the same day. The Google scoping doc was the starting plan (Oct 7–12) and is updated from this file.

## Key decisions

The big calls, each with what I decided, what else I considered, why, what it cost and what I'd do differently now.
Calls that didn't work out are marked **Didn't work**. Dates point into the full log.
"I" is Kanwal; "Claude" is the coding agent, which wrote the code and tests from Oct 18 while I made the decisions.

### 1. Answer keys are file + character positions, not chunk ids (Oct 7)
- **Decided:** every answer's place is stored as a file and a character span. A search result counts as found when its
  chunks cover at least half of the answer's characters.
- **Considered:** chunk ids, as many RAG evaluations use; grading only the final answer with an AI.
- **Why:** chunk ids change with every chunking, so each way of cutting would need its own test set. Positions don't, so
  one test set grades every chunking fairly, and the hit rule is plain arithmetic.
- **Cost:** every copy of an answer must be found and marked (the FastAPI docs repeat themselves; one install command is
  on 9 pages). A Windows line-ending bug shifted every position, so files are LF-only and a checker guards that.
- **Now I'd:** build the "find every copy" check on day one. Missed copies were the most common labeling difference.

### 2. The main score is "found within the same 2,000 tokens" (Oct 7-14)
- **Decided:** the main score is the share of questions whose answer is inside the first 2,000 tokens a search returns,
  counted with the answer writer's own tokenizer. Top 1/3/5/10 and MRR are reported too.
- **Considered:** top-k recall and MRR as the main score.
- **Why:** five 500-token chunks hold far more text than five 200-token chunks, so top-k rewards big chunks for size.
  A fixed budget is also what the answer writer actually reads.
- **Cost:** the budget is tied to one tokenizer (gpt-4o-mini's); an emoji split between tokens crashed the first run.
- **Now I'd:** test the budget size early. The 2,000 / 4,000 / 8,000 test came in the last week and showed a bigger
  budget helps several-piece questions only part of the way.

### 3. SQuAD proves the grader; FastAPI picks the strategy (Oct 10, Oct 28)
- **Decided:** start on SQuAD (Wikipedia, labels already in character positions), then build a FastAPI docs set of 107
  questions for the real comparison. SQuAD stays as a grading check only.
- **Considered:** SQuAD alone; extra public datasets for each hard question kind (parked: scope).
- **Why:** SQuAD's questions reuse the passage's words (60% word overlap against 37% for my own questions), which favours
  keyword search. Technical docs with code, lists and tip boxes are what RAG users actually search.
- **Cost:** writing and labeling the FastAPI set: two labelers, a reconciliation and three full checks.
- **Finding:** who writes the question changes the winner. At 500-token chunks keyword search beats search by meaning
  on SQuAD's own questions (93% against 75%), and search by meaning wins on mine (100% against 62%, 8 questions).
- **Now I'd:** move to the target documents a week earlier.

### 4. Structure chunking on typed pieces, built generically (Oct 24)
- **Decided:** a parser turns each document into typed pieces (heading, paragraph, code, list, table, box) with
  positions; structure chunking keeps a section together and an intro sentence with the code or list it introduces.
  Components work on these pieces, never on FastAPI-only rules.
- **Considered:** fixed sizes only; parent-child retrieval; AST-based code chunking; contextual retrieval.
- **Why:** fix document problems where they start (at ingest and chunking), not at question time.
- **Result:** top or tied-top in all three FastAPI question groups. The gains were mostly on text, list and box answers,
  not code: probably because structure chunks are smaller under the same budget. That corrected our first explanation.
- **Cost:** a parser per file format; only Markdown and plain text exist so far.
- **Now I'd:** test structure chunks of 256 / 512 / 1,024 tokens, as planned; it waited on an embedding model that
  reads longer text and slipped past the cohort.

### 5. Ties are ties; how the winner is picked (Oct 24, Nov 10, Nov 16) **Didn't work, then fixed**
- **Decided:** every gap gets a 95% range from a paired bootstrap. The best score wins, and an exact tie goes to the higher
  MRR. A setup whose gap to the best could be luck wins instead only when it is at least 2x faster in every timed round,
  its slowest round beats the best's fastest, and it saves at least 500 ms per question. Every gap is measured against
  the best score, so speed changes only the pick, never what counts as "clearly worse".
- **Didn't work:** the first rule let the fastest tied setup win. It recommended 65% over 79% to save 3 ms, because with
  34 questions almost every gap "could be luck". The same mistake nearly came back with the speed rule (55% over 65%
  to save 32 ms), so the 500 ms minimum was added. The final review found one more flaw: after speed changed the pick,
  every gap was re-measured against the faster setup, so "clearly worse" could quietly change; fixed Nov 16.
- **Considered:** picking the top score with no error bars; significance tests only (the sign test stays as information).
- **Why:** with 20 to 59 questions per group, an honest tool must say when it can't tell setups apart.
- **Cost:** a rule that takes a worked example to explain.
- **Now I'd:** write the rule with real numbers before building it.

### 6. A locked strategy list; GraphRAG left out (Oct 15, Oct 24)
- **Decided:** compare 3 chunkings x 4 searches (keyword, meaning, hybrid, hybrid + re-ranker) plus a random ruler.
  Out: GraphRAG, overlap variants, query decomposition, splitting code names, code in separate files, an AutoRAG run.
- **Considered:** every technique in the literature; adding parent-child and contextual retrieval as well.
- **Why:** a few strategies measured well beat many measured badly in seven weeks. GraphRAG wins on questions about a
  whole collection, which these test sets don't have, at a far higher indexing cost.
- **Cost:** none of the techniques that target several-piece questions were tested, and that is where every setup
  fails. Agentic retrieval and a second embedding model moved past the cohort.
- **Now I'd:** keep one several-piece technique (query splitting or parent-child) in scope.

### 7. A question writer instead of contextual retrieval (Oct 25, Oct 28)
- **Decided:** build a writer that creates test questions with answer keys for any documents; contextual retrieval
  moved out (Marina, PR #3).
- **Considered:** contextual retrieval, which had the strongest published evidence of the candidate strategies.
- **Why:** the scores need questions with marked answers, and most users have documents but no such questions. Without
  the writer most users can't run the tool at all.
- **Cost:** the largest share of the time and the spend (each full build $11-20 on Sonnet and JEV).
- **Result:** 79% of the 97 questions of the last full build usable in an independent review by an AI agent (90% of
  those answerable from one file); the separate path for several-page questions stayed below the 70% bar (decision 11).
- **Now I'd:** test one-page and several-page questions separately from day one.

### 8. Questions written passage-first, checked by other companies' models (Oct 25)
- **Decided:** the writer picks a passage and writes a question it answers, so the first answer place is known by
  construction. Other copies are found by a cheap filter (JEV) and a careful judge (Claude Sonnet) from a different
  company than the writer; Python checks every quoted answer against the file.
- **Considered:** letting a model write questions from whole documents and then searching for the answers.
- **Why:** my concern was "RAG grading RAG": a model that writes and grades its own keys shares its own blind spots.
- **Cost:** more models, more steps and more checks to maintain.
- **Now I'd:** measure how well the copy finder works before building around it.

### 9. No hand fixes in generated questions (Oct 31)
- **Decided:** a bad generated question or key is never edited by hand. The prompt, strategy or check is fixed and the
  set regenerated; a row that still fails is rejected and counted.
- **Considered:** hand-correcting rows, which is faster and gives a cleaner set.
- **Why:** the product has to work alone on any user's documents; a hand-fixed set would hide its real accuracy.
- **Cost:** slower progress and more rejected rows, but the 79% is a real number.
- **Now I'd:** keep the same rule; it is what makes the 79% real.

### 10. JEV as a cheap first filter, Sonnet as the judge, with score bands (Nov 1)
- **Decided:** JEV scores every section for every question; my three bands decide what happens (below 0.7 dropped,
  0.7-0.9 Sonnet decides, 0.9 and above kept); at most 40 sections reach Sonnet.
- **Considered:** Sonnet reading everything (59 questions x 870 sections = about 51,000 checks: too costly); a word-search
  shortlist (missed copies); Claude Haiku for the top band.
- **Result:** 93% of known answer places survive the filter.
- **Didn't work:** Haiku accepted weak sentences, so Sonnet does that too. Finding every copy of an answer reached 27%,
  then 45%, against an 85% target. Re-scoring the setups on the rebuilt keys moved results by at most 8 points and kept
  the same top group, so the misses matter less than the share suggests.
- **Now I'd:** test the filter against the target before building the steps around it.

### 11. Several-page questions: stopped and stated as a limit (Nov 4-9) **Didn't work**
- **Decided:** give questions that need several pages a fixed deadline (Nov 7), then report what is left as a limit.
- **Tried:** joining checked one-page questions into chains (the MuSiQue method). Of 1,092 candidate links 7 were real,
  and those failed because the second question already named its subject, so a reader could skip the first page.
- **Why stop:** Marina's direction was to finish the core and present; she knows no method that proves a gathered list
  complete.
- **Cost:** the scored sets hold no tool-written several-page questions, and the search side fails on them too (7 of my
  10 several-piece questions found by none of the 12 setups).
- **Now I'd:** try documents that link to each other, and agentic retrieval, first.

### 12. One fixed, cheap answer writer (Oct 21)
- **Decided:** gpt-4o-mini at temperature 0 with one prompt writes every answer; only the search changes.
- **Considered:** a local model (Llama 3 8B or Qwen 2.5 7B), for documents that can't leave the
  machine: planned only if time allowed, not built.
- **Why:** the documents are public; 675 answers cost $0.28; its public tokenizer sets the text budget.
- **Cost:** 167 of 675 answers still add facts that aren't in their passages; the faithfulness check catches them.
- **Now I'd:** test one local model on a small sample.

### 13. The judge is chosen and checked on my hand labels (Nov 9-10)
- **Decided:** two candidate judges ran the same prompts on my 60 hand-labeled answers; both passed every bar. Argon was
  chosen because it comes from a different company than the model that marked the keys (Claude), agreed best with the 25
  labels I never changed, and repeated its own verdict more often. Then I labeled 20 new answers and froze the labels
  before its verdicts were seen: faithful 20 of 20, correct 16 of 20.
- **Considered:** Claude Sonnet (passed every bar too, slightly better on correct: 92% against 88%); Gemini 3.8 Flash, cheaper (untested: Google was
  overloaded); public benchmarks (none score current models as judges).
- **Why:** studies find models favour their own family, and only agreement with a person shows a judge is right.
- **Cost:** $14.93 for the judge test, $16.63 to judge all 675 answers, and 80 hand labels of my time.
- **Didn't work:** the first "correct" prompt agreed only 77%; two lines from my labeling rubric raised it to 88%. The
  judge is still lenient: it called 3 of the 6 answers I graded "partly correct" fully correct.
- **Now I'd:** hold labels back from the start. Marina pointed out that choosing the judge on the same 60 labels makes
  that number optimistic.

### 14. Answer keys checked by a careful-reader standard (Oct 25, Nov 10) **Didn't work fully**
- **Decided:** every key is judged as a smart reader with the documents' background would read it: each marked piece
  must make sense alone, every claim in the expected answer must have a quote, and "not given" is said honestly.
- **Considered:** trusting the two-labeler process.
- **Didn't work fully:** after two labelers and three full checks, a strict re-check of 12 keys still found flaws in 6
  (a list item without its lead-in, a pronoun without its subject, answers claiming more than their quotes). All 6
  were fixed on Nov 10.
- **Cost:** the keys were marked by AI labelers and reviewed by me; no second person labeled the same questions, so
  agreement between human labelers is unmeasured.
- **Now I'd:** get a second human labeler on a sample.

### 15. Check before paying, and trace every call (Nov 1)
- **Decided:** before any paid run: tests with fake replies, then 1-2 real rows, then the full run. Every model call is
  traced; full mode prints a cost estimate and refuses to start above the spending limit.
- **Considered:** running and fixing as you go.
- **Why:** a paid run that fails on a bug a free check would catch is wasted money.
- **Cost:** slower start on every paid step. It still missed one thing: the first real pooling run crashed on a missing
  library that fake replies couldn't reveal, so a small real run stays part of the rule.
- **Now I'd:** add one tiny real call to the free checks.

### 16. Who writes the code (Oct 18)
- **Decided:** from week 2 the coding agent writes the code and tests; I make the decisions, design the test cases,
  write my own questions and labels, and approve every PR (from Oct 24 only after an enforced multi-agent review).
- **Considered:** writing all code myself.
- **Why:** time: seven weeks for a full evaluation tool.
- **Cost:** I have to be able to explain every piece, which is why this log, the architecture diagram and
  `evaluation/MODELS.md` exist.
- **Now I'd:** hold a short explain-it-back session after each PR.

## 1. The plan

**Problem.** Engineers building RAG pick chunk size, embedding model and search method by gut or tutorial defaults. The right choice differs per document set and per kind of question, so it has to be measured.

**The tool.** Input: a folder of documents and a test set of questions whose answer locations are known (file + character span). It runs several retrieval strategies, scores each with deterministic metrics, and outputs a ranked table, results split by kind of question and by where the answer sits, and the winning configuration. It compares and recommends; it does not build the whole RAG. AutoRAG does something similar; this is a from-scratch harness and a comparison study.

**Principle: build generically, measure what's present** (2026-10-24, Kanwal). The product is meant for any company's documents, so every component works on any document of a supported format, never on FastAPI-only rules. Only the measurements are limited: findings come from the corpora that have labeled questions. A content type or format the corpora lack is still supported where the format allows, and reported as "not measured".

**Success.** A ranking of strategies that can be defended: found in the top 1/3/5/10, MRR, and found within a fixed text budget, reproducible run to run, on two corpora, split by question kind and by where the answer sits. Results are directional, not statistically proven (Marina, PR #2).

**Architecture: the layers and what each one does.** A problem is fixed in the layer where it starts. Problems in the documents themselves (structure, cut code blocks, tables) are fixed once at ingest or chunking time; query-time steps (the agent) handle what depends on the question (wording, multi-step questions) and act as a safety net, not as the fix for document structure.
| Layer | Generic design | Built | Next |
|---|---|---|---|
| 1. Ingest | a parser per file format turns a document into text plus typed elements (heading, paragraph, code, table, list, caption, ...) with character positions | plain text, Markdown; unreadable files reported | PDF next; HTML and Word later |
| 2. Chunk | strategies work on elements, not on format marks | fixed size (500, 200), cut between words; structure chunking | structure maximum 256 / 512 / 1,024 (needs the API embedding model, after the cohort); parent-child skipped (2026-11-09); contextual notes a later addition (2026-10-28) |
| 3. Search | interchangeable searchers, each returning one ranked list | random, BM25, bge-small, hybrid, rerank (hybrid's top 20 reordered by a local re-ranker, 2026-11-09) | API embedding model; agentic loop (after the Nov 10 freeze); JEV as a paid re-ranker |
| 4. Grade | character-span answer keys; strategy-blind | top k, MRR, fully covered, touched, text budget, share of pieces | right file; touched / fully / pieces at the budget |
| 5. Report | results split by any label (group, question kind, where the answer sits, trap tag); groups under about 5 questions marked "too few to compare" | split by group, answer shape, where, kind, tag; margins of error; recommendation and REPORT.md, with speed in the pick rule (2026-11-10); winning-configuration file picked on all questions together; results page (site/index.html) | a tie rule for the answer score |
| 6. Answer and judge | generator and judge are config settings; the judge comes from a different company | generator: gpt-4o-mini-2024-07-18, temperature 0, prompt `prompts/answer_v1.txt`, answers from all nine setups (2026-11-08); 60 hand labels; judge Gemini 4 Argon (prompts `judge_faithful_v1`, `judge_correct_v2`), chosen on the 60 labels; answer scores per setup; fast / full mode in one command (2026-11-09) | Gemini 3.8 Flash test; rerank in the answer step |

**Formats.** Supported now: plain text and Markdown; other files are reported as not read. PDF is the format most company documents arrive in, so it is the next parser after the cohort's core work; a PDF needs a layout parser (fonts, frames, positions) to recover code blocks and tables, and its answer keys are positions in the parser's extracted text. Planned as a stretch: the same FastAPI pages as Markdown and as PDF with the same questions, to measure what the PDF step costs (Kanwal confirmed 2026-10-25). Word and HTML: future parsers.

**Strategies.** Every strategy returns one ranked list for the original question, so the grader doesn't know which strategy produced it.
| Strategy | When | Status |
|---|---|---|
| Random order (ruler check only) | Oct 20 | built |
| BM25 keyword search (the baseline to beat) | Oct 20 | built |
| bge-small search by meaning, local | Oct 20 | built |
| Chunk sizes 200 and 500 tokens with bge-small (800 only with a model that reads at least 800 tokens) | Oct 27 | built |
| Hybrid BM25 + meaning, the standard recipe (reciprocal rank fusion, equal say, 60) | Oct 27 | built |
| Structure chunking on typed elements: never split an element; glue an intro paragraph to the code, table or list after it (and a short explaining paragraph after it); a heading starts a chunk; split an element only if it alone is too long; its maximum tested at 256 / 512 / 1,024 with the API model | Oct 27 (maximum: Nov 3) | built |
| A second, API embedding model (text-embedding-3-small; voyage-code-3, trained on code) | after the cohort's core work (lowered 2026-10-31; Marina allowed the slip) | planned, model not chosen |
| Contextual retrieval: an AI-written note placing each chunk in its document, used for search only | later addition | moved out of the cohort plan (Marina, PR #3; Kanwal agreed 2026-10-28): the test-question writer takes its place |
| Agentic retrieval: normal search, then an AI reads the returned text and may ask for up to 2 more searches or the neighbouring chunk, following written rules; it uses only the returned text, never outside knowledge | after the Nov 10 freeze (Kanwal, 2026-11-09; it was on the Nov 3 milestone) | planned, not built |
| Parent-child: search small pieces, return the whole section | — | skipped (2026-11-09: "if time", on no milestone; structure chunking already keeps a section's elements together) |
| Re-ranking: a model reads the question with each of the top candidates and reorders them (hybrid's top 20) | 2026-11-09 | built: default BAAI/bge-reranker-base (default agreed by Kanwal, 2026-11-10), bge-reranker-v2-m3 a setting (about 3–4x slower on a CPU); JEV as a re-ranker not built |
| Code kept in separate files, linked to its page | — | out (strategy list locked 2026-10-24) |
| Overlap 0 / 20%; query decomposition; splitting code names at underscores for BM25 (`status_code` vs "status code") | — | out (strategy list locked 2026-10-24) |
| AutoRAG comparison | — | out (strategy list locked 2026-10-24) |
| GraphRAG; a question router | — | out of scope; parked |

**Metrics.** Exact list of what is built and what is not: `evaluation/GRADING_RULES.md` section 9.

**Models.** Search, generator and judge models are settings in the config file (`config.example.toml`, 2026-11-09); the question writer still uses constants at the top of its modules (its config settings are read and checked but not used yet).
| Step | Choice | When |
|---|---|---|
| Embeddings | bge-small-en-v1.5, local, pinned version | built |
| Second embeddings | an API model | not chosen; after PR #5 (lowered priority 2026-10-31) |
| Generator (writes the answers) | gpt-4o-mini-2024-07-18, temperature 0, prompt `prompts/answer_v1.txt`; a local model (Llama 3 8B or Qwen 2.5 7B) planned, not built | built (2026-11-08) |
| Judge (grades the answers) | Gemini 4 Argon, chosen 2026-11-09 by accuracy on the 60 hand labels (Claude Sonnet 5.5 also passed every bar; Gemini 3.8 Flash untested, Google overloaded) | built |
| Re-ranker | BAAI/bge-reranker-base, local, pinned; bge-reranker-v2-m3 as a setting | built (2026-11-09) |
| Question writer (writes test questions and marks answer places) | reading every section gpt-6-luna; writing questions gpt-6.1-sol; judging answer places Claude Sonnet 5.5; first filter JEV (TypeSafe AI); final check of several-page questions gpt-6.1-sol (2026-10-31, 2026-11-01, 2026-11-07) | built |
| Text-budget tokenizer | the generator's (gpt-4o-mini's is public and works offline) | built (tiktoken o200k_base) |

**Privacy.** Users bring their own API keys, so documents go only to the provider they choose. Embeddings default to a local model; a local generator is planned (not built) for documents that can't leave the machine. Local mode makes no network calls (to be unit-tested); logs never contain document text. This project's corpora are public, so an API generator is fine here.

**Test sets.** SQuAD: 87 rows, 60 dev / 27 holdout. FastAPI: Kanwal's own questions, every question kind covered rather than a fixed count (Marina, PR #2), some deliberately answered by code, lists or tables; each tagged with its kind; 30% held out before any tuning. Corpus prepared with the referenced code inserted where the include line was, as a reader sees it ("code in separate files" was a candidate variant, out since the 2026-10-24 strategy lock). Corpus: the tutorial and advanced pages plus 12 top-level pages where FastAPI explains itself (98 pages, ~107,000 words; release notes, contributor and translation pages left out). FastAPI's tip/warning boxes (`///` blocks) are an element type too.

**Answer step.** Nov 3: generate answers from all nine compared setups (2026-11-08; first planned for the top two strategies); Kanwal hand-labels ~60 (faithful yes/no; correct / partly / wrong), trap rows over-represented. Nov 10: an LLM judge, trusted only with ≥80% agreement, recall on unfaithful answers and Cohen's kappa; a low recall on unfaithful fails the judge even at ≥80% agreement. Users without an answer key can still get the faithfulness check (the judge compares the answer with the chunks it was given); correctness needs sample questions with known answers.

**Later weeks.**
| Date | Work |
|---|---|
| Nov 3 | agentic retrieval (and the test: structure chunking vs agent-reads-neighbours on code answers, cost included); the test-question writer (replaces contextual retrieval; split with Nov 10 settled 2026-11-08: the one-page writer in PR #4, several-page questions a known limit); second embedding model; answer generation from all nine compared setups (2026-11-08); ~60 hand labels; Docker + GitHub Actions. If it overflows, the second embedding model moves to Nov 10 |
| Nov 10–17 | (replanned 2026-11-10 after Marina's PR #4 review: only what the core needs, then presentation) small functionality first: speed in the winner rule, the judge's agreement on held-back labels, a list of the questions the winning setup missed, Kanwal's sign-off on the open items (the flagged answer keys if quick); then the README written to present the project, with a "Future features" section, the results page live, the repo public, a demo. The HR corpus and further several-page work are dropped from the cohort plan |
| Nov 17 | README with findings, charts, limits (formats and content types not measured, strategies not tested and why), demo video, repo public |
| Nov 19 | final presentation |
| after the cohort | agentic retrieval; the second embedding model; a user's own questions as examples for the question writer; PDF parser and the Markdown-vs-PDF comparison; Word and HTML parsers |

**Milestones (Marina's revised timeline, 2026-10-15).**
| Date | Deliverable | Status |
|---|---|---|
| Oct 13 | test set, grading rules, data notes | done (PR #1) |
| Oct 20 | one command runs grader + chunker + BM25 + one local embedding model + random on SQuAD, prints a table | done (PR #2) |
| Oct 27 | FastAPI corpus + own questions (some held back before tuning); chunk sizes; keyword + embedding mix; second embedding model; cost and speed; margins of error; lock the strategy list | done (PR #3, merged 2026-10-28) except the second embedding model (moved, Marina allowed) |
| Nov 3 | agentic retrieval; answers (from all nine compared setups, 2026-11-08); ~60 hand labels; Docker + GitHub Actions running tests and a small eval on every push | done except agentic retrieval (moved after the freeze, 2026-11-09) |
| Nov 10 | LLM judge + agreement; final runs on both corpora; results page on GitHub Pages; no new features after | judge and agreement done; final runs on FastAPI and SQuAD done; results page live on Netlify since 2026-11-14 (https://rag-strategy-evaluator.netlify.app; GitHub Pages not needed); the HR corpus dropped (Marina, PR #4) |
| Nov 17 | README with findings and charts (and a paragraph on strategies not tested, and why), demo video, repo public, talk rehearsed | README with findings, charts and the strategies not tested written (2026-11-11); slide deck drafted; the demo video, the repo public and the rehearsal not yet |
| Nov 19 | final presentation | |

## 2. Where things stand (2026-11-17)

- **Merged:** PR #1 (test set and grading rules), PR #2 (grader and first searches), PR #3 (FastAPI set, chunking, hybrid, margins of error, recommendations), PR #4 (question writer, answers, judge, product basics, re-ranking). What is built is listed exactly in `evaluation/GRADING_RULES.md` section 9.
- **Final week, branch `week-06-final`:** the speed rule in the winner choice, the judge checked on 20 frozen labels (faithful 20 of 20, correct 16 of 20), the list of missed questions in REPORT.md, the six flagged answer keys fixed, the README (findings, charts, architecture diagrams, limits, future features), `evaluation/MODELS.md`, and the results page live at https://rag-strategy-evaluator.netlify.app.
- **Final results:** search, results/2026-11-16_210400_dev (the same scores, gaps and picks as results/2026-11-10_145351_dev); answer scores, results/2026-11-09_153031_answer_scores; judge hold-out, results/2026-11-10_150001_judge_holdout (summarised in the README).
- **Done for Marina's Week 7 checklist:** this decision log (2026-11-15), repo cleanup and a fresh-clone test (2026-11-15), a slide deck draft, and the final review (2026-11-16: one winner-rule flaw and stale lines fixed; log).
- **Final PR:** PR #5 opened 2026-11-16, target role at the top (AI Engineer: LLM evaluation and production reliability); approved by Marina 2026-11-17 (section 3). Her suggestions on the README, the results page and the repo are being worked in before Demo Day (log 2026-11-17). Pushed to PR #5 and the results page redeployed the same day (log). **Left:** Kanwal reads the README, merging PR #5, rehearsing the talk. The repo is not public yet; Marina leaves the timing to Kanwal (after the demo is fine).
- **Not done, stated as limits or future work:** agentic retrieval, a second embedding model, several-page questions in the scored sets, a second human labeler, PDF input.

## 3. Marina's answers

**PR #1 (2026-10-12):** keep SQuAD for now, FastAPI will be better later; text budget + k = 1/3/5/10 confirmed; no extra datasets for hard kinds (scope creep), FastAPI instead; answer rubric fine, add recall on unfaithful or kappa. 13 of her 14 comments are done (log below); comment 12, a second labeler, closed 2026-10-28 (log, Labeling rules).

**PR #2 (2026-10-21), approved:** question count — coverage over a number, results are directional; API embedding model — worth adding, may slip a week. Her other comments (generator, AutoRAG, the Google doc, the chunker, a lean repo) are answered in the log, 2026-10-21.

**PR #3 (2026-10-28), approved:** (1) build the question writer now and move contextual retrieval to a later addition ("a good catch"); (2) keep SQuAD as a grading check and for the "who wrote the question" finding, and let FastAPI do the strategy comparison; (3) hand-check a sample of keys, or skip it if the log states the awareness that inter-annotator agreement is unmeasured. Line notes: hybrid search keeps equal weights for now; a fast and a full mode are needed for the judge; the speed and cost targets are reported, not tuned against; the winning-configuration export is needed and quick; speed must be measured over repeated runs ("something could be 2x as fast on a single run but not over repeated runs"). Kanwal's decisions on these: log, 2026-10-28.

**PR #4 + #5 (2026-11-10), approved:** (1) several-page questions: state the limit in the README, possibly as a follow-up; she knows no method that proves a gathered list complete, and pooling is the standard practice; the last week goes to presentation even if some functionality isn't perfect. (2) Speed counts in the winner rule when the quality gap could be luck, but only decides when the speed difference is large enough to be real. (3) Answer-key quality: worth a look if quick and the presentation still gets done; a large re-labeling goes to a future TODO. (4) Skip the OPM corpus: add only what the core functionality needs. Line notes: build only what is absolutely necessary, then presentation; she will give feedback "next Wednesday" on the final README, the repo and the presentation ("selling it is REALLY important"); a "Future features" section can hold the rest. The judge was picked on the same 60 labels its agreement is reported on, which makes that number optimistic: hold 15-20 labels back as a test set. Before finishing, answer the open items that need Kanwal's sign-off. Suggestion, if fast: per-question results that say which questions failed. Kanwal's decisions on these: log, 2026-11-10.

**PR #5 (2026-11-17), approved:** (1) lead the README with the results: the finding and the first chart above "How it works"; (3) split the architecture diagram (layers apart from the AI models) and give "Why trust it" more prominence; (4) show production reliability: the CI that fails when the grading numbers change, the spending gates; (5) brand the results page (name, links, an impact headline up front) and move AutoRAG from the opening to the bottom, since it undersells the work; (6) a license file at the root, an example REPORT.md, a quick start without the re-ranker; (7) the 59 tool-written questions were git-ignored, so one headline row could not be reproduced: publish them or say so. Her answers: agentic retrieval first after the cohort (the evaluator found that failure, it fits the target role; a ladder from cheap to expensive with cost and speed per step, after writing several-piece questions to measure it); making the repo public is up to Kanwal, after the demo is fine. Positioning: present the project as an evaluation suite, not a chatbot with off-the-shelf evals, with the random ruler, character-position keys, the checked judge, plain-Python metrics and the held-back set up front; suggested resume bullets. Kanwal's decisions on these: log, 2026-11-17.

## 4. Open items

**For Kanwal to decide (from PR #5, 2026-11-17):** the MIT license, AutoRAG at the bottom and these changes going into PR #5 itself are decided (Kanwal, 2026-11-17; log). Open: which links go on the results page besides GitHub (the repo link waits until it is public); after the cohort, agentic retrieval first as Marina advises. Earlier items: all signed off on 2026-11-10 (the 6 answer keys fixed; the five agent-chosen items agreed as recommended; log). Left: update the Google scoping doc from section 1 after the README (Claude drafts, Kanwal pastes or approves).

**From Marina's PR #4 review, to do this week** (section 3; details of the first two agreed with Kanwal before building):
- Speed in the winner rule (agreed 2026-11-10, built the same day): within a tie that could be luck, the faster setup wins when it is at least 2x faster, its measured times do not overlap the other's, and it saves at least 500 ms per question (settings `report.speed_wins_times`, `report.speed_wins_ms`; the 500 ms is Claude's addition, agreed by Kanwal the same day).
- The judge's agreement reported on 20 new answers labeled by Kanwal (agreed 2026-11-10; done the same day: faithful 20 of 20, correct 16 of 20; log).
- A list of the questions the winning setup missed, in REPORT.md (Kanwal agreed 2026-11-10; built the same day).
- The open items above signed off by Kanwal. The 6 flagged answer keys: fixed 2026-11-10 (log).

**Later work (the README's "Future features"), recorded so it is not lost:**
- The HR corpus (US OPM leave fact sheets) as a test on new documents (dropped from the cohort plan, Marina PR #4).
- Several-page questions: bridges written from the linking page, the existing methods on documents that link to each other, a stronger model (Claude Sonnet, about $0.50) for the "hands over answer values" check, pooling of the checked FastAPI and SQuAD sets, the wording gate and confirmation checks on one-page questions.
- A second labeler on a sample of answer keys, with agreement reported (Marina PR #4: a TODO if large).
- Search techniques for questions needing several pieces, none tested yet (Kanwal asked to record them, 2026-11-10; the 7 such questions of his 20 dev questions were missed by all 12 tested setups): a much larger basket (20-50 chunks; today's models read that much, at a higher cost per answer); parent-child, returning the whole section a small piece sits in (several pieces on one page); splitting the question into sub-searches merged into one list (comparisons); diversity in re-ranking, so near-duplicates don't fill the basket (lists); agentic retrieval, reading what was found and searching again for what is missing (chains). Research: MultiHop-RAG (Tang and Yang, 2024, arXiv 2401.15391) on weak single-round retrieval for multi-hop questions; IRCoT (Trivedi et al., ACL 2023, arXiv 2212.10509) on step-by-step retrieval.
- "Check my keys": run the question writer's content checks (each marked piece makes sense alone, every claim of the expected answer backed by a quote, copies searched) on a user's own questions file, and list the suspicious keys for the user to fix (Kanwal agreed 2026-11-10; log).
- A user's own questions as examples for the question writer (after the freeze; measured against what the writer's questions are now, with a check that it does not copy them).
- The agreement report between a user's questions and the generated ones, as a feature (done once by hand, 2026-11-09).
- Gemini 3.8 Flash as a cheaper judge, tested on the same 60 labels; Argon's price doubles on Nov 30.
- Second embedding model: OpenAI text-embedding-3-small (reads 8,191 tokens) or voyage-code-3 (trained on code, 32,000 tokens); not chosen.
- PDF input as the next parser; Word and HTML later.

**Settled and kept here for reference:** margins of error (built 2026-10-24; results are directional, Marina PR #2); hybrid keeps equal weights (Marina, PR #3); fast and full mode, the winning-configuration export and prompts as versioned files (all built 2026-11-09; the writer's 76 prompts moved byte for byte, proved by `tests/test_prompt_files.py`); the latency and cost targets are reported, not tuned against.

## 5. Decision log

Moved to [docs/DECISION_LOG_FULL.md](DECISION_LOG_FULL.md): every dated entry since Oct 1, with who decided and why.
