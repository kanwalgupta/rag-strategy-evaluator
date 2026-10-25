# DECISIONS — the plan and every decision

This file is the source of truth for the project plan and for every decision, with its date, who decided and why. The Google scoping doc was the starting plan (Oct 7–12); it is now updated from this file (2026-10-21). Longer write-ups of the entries before 2026-10-21 are kept in a local working file.

## 1. The plan

**Problem.** Engineers building RAG pick chunk size, embedding model and search method by gut or tutorial defaults. The right choice differs per document set and per kind of question, so it has to be measured.

**The tool.** Input: a folder of documents and a test set of questions whose answer locations are known (file + character span). It runs several retrieval strategies, scores each with deterministic metrics, and outputs a ranked table, results split by kind of question and by where the answer sits, and the winning configuration. It compares and recommends; it does not build the whole RAG. AutoRAG does something similar; this is a from-scratch harness and a comparison study.

**Principle: build generically, measure what's present** (2026-10-24, Kanwal). The product is meant for any company's documents, so every component works on any document of a supported format, never on FastAPI-only rules. Only the measurements are limited: findings come from the corpora that have labeled questions. A content type or format the corpora lack is still supported where the format allows, and reported as "not measured".

**Success.** A ranking of strategies that can be defended: found in the top 1/3/5/10, MRR, and found within a fixed text budget, reproducible run to run, on two corpora, split by question kind and by where the answer sits. Results are directional, not statistically proven (Marina, PR #2).

**Architecture: the layers and what each one does.** A problem is fixed in the layer where it starts. Problems in the documents themselves (structure, cut code blocks, tables) are fixed once at ingest or chunking time; query-time steps (the agent) handle what depends on the question (wording, multi-step questions) and act as a safety net, not as the fix for document structure.
| Layer | Generic design | Built | Next |
|---|---|---|---|
| 1. Ingest | a parser per file format turns a document into text plus typed elements (heading, paragraph, code, table, list, caption, ...) with character positions | plain text | Markdown (Oct 27); HTML and PDF as later parsers (see below) |
| 2. Chunk | strategies work on elements, not on format marks | fixed size, cut between words | structure chunking (Oct 27); parent-child, contextual notes |
| 3. Search | interchangeable searchers, each returning one ranked list | random, BM25, bge-small | hybrid (Oct 27); API embedding model; agentic loop (Nov 3) |
| 4. Grade | character-span answer keys; strategy-blind | top k, MRR, fully covered | text budget, touched (Oct 27); fraction for "all" rows; right file |
| 5. Report | results split by any label (group, question kind, where the answer sits, trap tag); groups under about 5 questions marked "too few to compare" | split by group | split by any label (Oct 27) |
| 6. Answer and judge | generator and judge are config settings; the judge comes from a different company | — | generator Nov 3; judge Nov 10 |

**Formats.** Supported now: plain text. Oct 27: Markdown. PDF is the format most company documents arrive in, so it is the next parser after the cohort's core work; a PDF needs a layout parser (fonts, frames, positions) to recover code blocks and tables, and its answer keys are positions in the parser's extracted text. Planned as a stretch: the same FastAPI pages as Markdown and as PDF with the same questions, to measure what the PDF step costs (proposed, Kanwal to confirm). Word and HTML: future parsers.

**Strategies.** Every strategy returns one ranked list for the original question, so the grader doesn't know which strategy produced it.
| Strategy | When | Status |
|---|---|---|
| Random order (ruler check only) | Oct 20 | built |
| BM25 keyword search (the baseline to beat) | Oct 20 | built |
| bge-small search by meaning, local | Oct 20 | built |
| Chunk sizes 200 and 500 tokens with bge-small (800 only with a model that reads at least 800 tokens) | Oct 27 | MVP |
| Hybrid BM25 + meaning, the standard recipe (reciprocal rank fusion, equal say, 60) | Oct 27 | MVP |
| Structure chunking on typed elements: never split an element; glue an intro paragraph to the code, table or list after it (and a short explaining paragraph after it); a heading starts a chunk; split an element only if it alone is too long | Oct 27 | must-have |
| A second, API embedding model (text-embedding-3-small; voyage-code-3, trained on code) | Nov 3 (Marina allowed the slip) | planned |
| Contextual retrieval: an AI-written note placing each chunk in its document, used for search only | Nov 3 | planned |
| Agentic retrieval: normal search, then an AI reads the returned text and may ask for up to 2 more searches or the neighbouring chunk, following written rules; it uses only the returned text, never outside knowledge | Nov 3 | planned |
| Parent-child: search small pieces, return the whole section | by Nov 10 | planned |
| Code kept in separate files, linked to its page | by Nov 10, if time | candidate |
| Overlap 0 / 20%; query decomposition; splitting code names at underscores for BM25 (`status_code` vs "status code") | if time | candidates |
| AutoRAG comparison | last week, if time | optional |
| GraphRAG; a question router | — | out of scope; parked |

**Metrics.** Exact list of what is built and what is not: `evaluation/GRADING_RULES.md` section 9.

**Models.** Each step's model is a setting in a config file, not fixed in code.
| Step | Choice | When |
|---|---|---|
| Embeddings | bge-small-en-v1.5, local, pinned version | built |
| Second embeddings | an API model | Nov 3 |
| Generator (writes the answers) | gpt-4o-mini; a local model (Llama 3 8B or Qwen 2.5 7B) only if time allows | Nov 3 |
| Judge (grades the answers) | a different company from the generator, e.g. Claude or Gemini | Nov 10 |
| Text-budget tokenizer | the generator's (gpt-4o-mini's is public and works offline) | Oct 27 |

**Privacy.** Users bring their own API keys, so documents go only to the provider they choose. Embeddings default to a local model; a local generator is an option when documents can't leave the machine. Local mode makes no network calls (to be unit-tested); logs never contain document text. This project's corpora are public, so an API generator is fine here.

**Test sets.** SQuAD: 87 rows, 60 dev / 27 holdout. FastAPI: Kanwal's own questions, every question kind covered rather than a fixed count (Marina, PR #2), some deliberately answered by code, lists or tables; each tagged with its kind; 30% held out before any tuning. Corpus prepared with the referenced code inserted where the include line was, as a reader sees it ("code in separate files" stays a variant). Corpus: the tutorial and advanced pages plus 12 top-level pages where FastAPI explains itself (98 pages, ~107,000 words; release notes, contributor and translation pages left out). FastAPI's tip/warning boxes (`///` blocks) are an element type too.

**Answer step.** Nov 3: generate answers for the top two strategies; Kanwal hand-labels ~60 (faithful yes/no; correct / partial / wrong), trap rows over-represented. Nov 10: an LLM judge, trusted only with ≥80% agreement, recall on unfaithful answers and Cohen's kappa; a low recall on unfaithful fails the judge even at ≥80% agreement. Users without an answer key can still get the faithfulness check (the judge compares the answer with the chunks it was given); correctness needs sample questions with known answers.

**This week (Oct 27), agreed 2026-10-24.**
| Priority | Item | Who |
|---|---|---|
| must | FastAPI corpus prepared (code inserted, one Python version); element counts; topic summaries | Claude |
| must | Kanwal's FastAPI questions (8 kinds covered; some answered by code, lists or tables); answer positions found and checked by script, reviewed by Kanwal | Kanwal, Claude |
| must | Markdown parser into typed elements; structure chunking; chunk size 200 next to 500 | Claude |
| must | Hybrid search (standard recipe) | Claude |
| must | Text budget column (needed once 200- and 500-token chunks are compared) and the "touched" column | Claude |
| must | "Where the answer sits" label (sentence, code, list, table, from the answer's position among the parser's elements) and results split by any label | Claude |
| must | Cost and speed columns; margins of error as paired counts with the sign test (pending what Marina expects) | Claude |
| must | Run both corpora; update DECISIONS and GRADING_RULES; PR #3 | Claude, Kanwal |
| cut first if short | structure chunking shrinks to code blocks only; then about 30 FastAPI questions with every kind still covered | |

**Later weeks.**
| Date | Work |
|---|---|
| Nov 3 | agentic retrieval (and the test: structure chunking vs agent-reads-neighbours on code answers, cost included); contextual retrieval; second embedding model; answer generation for the top two strategies; ~60 hand labels; Docker + GitHub Actions. If it overflows, contextual retrieval and the second embedding model move to Nov 10 |
| Nov 10 | LLM judge + agreement; parent-child; final runs on both corpora; results page on GitHub Pages; feature freeze |
| Nov 17 | README with findings, charts, limits (formats and content types not measured, strategies not tested and why), demo video, repo public |
| Nov 19 | final presentation |
| after the cohort | PDF parser and the Markdown-vs-PDF comparison, if not done in the last week; Word and HTML parsers |

**Milestones (Marina's revised timeline, 2026-10-15).**
| Date | Deliverable | Status |
|---|---|---|
| Oct 13 | test set, grading rules, data notes | done (PR #1) |
| Oct 20 | one command runs grader + chunker + BM25 + one local embedding model + random on SQuAD, prints a table | done (PR #2) |
| Oct 27 | FastAPI corpus + own questions (some held back before tuning); chunk sizes; keyword + embedding mix; second embedding model; cost and speed; margins of error; lock the strategy list | next |
| Nov 3 | agentic retrieval; answers for the top two strategies; ~60 hand labels; Docker + GitHub Actions running tests and a small eval on every push | |
| Nov 10 | LLM judge + agreement; final runs on both corpora; results page on GitHub Pages; no new features after | |
| Nov 17 | README with findings and charts (and a paragraph on strategies not tested, and why), demo video, repo public, talk rehearsed | |
| Nov 19 | final presentation | |

## 2. Where things stand (2026-10-24)

- **Week 2 done and merged** (PR #2, approved). `python -m evaluation.run` chunks the 32 files (457 chunks of up to 500 bge tokens, 10% overlap, cut only between words), runs random / BM25 / bge-small on the 46 answerable dev questions and prints one table per group.
- **Dev results (MRR):** SQuAD (n = 28) BM25 0.88, bge-small 0.65 — BM25 better on 12 questions, bge on 3 (paired sign test p ≈ 0.035). Hand-written (n = 8) bge 0.79, BM25 0.45 — bge better on 5, BM25 on 1 (p ≈ 0.22, not shown). Edge-case (n = 10) bge 0.73, BM25 0.63 (p ≈ 0.69). Groups differ in question kind and number of answer places, so methods are compared within a group. Random 0.00–0.01.
- **Week 3 (as of 2026-10-24 evening):** built and tested: the FastAPI corpus (98 pages), the Markdown parser, structure chunking, 200-token chunks, hybrid search, the text budget, "touched", "where the answer sits", speed, the sign test against BM25, and copies inside "all" rows; the run already covers SQuAD with three chunkings and four searches (section 5, 2026-10-24). **Not done yet:** the FastAPI questions file. Kanwal wrote K01–K40; Claude drafted 60 LLM-written ones in his style (Kanwal: "I really like these questions"). None are labeled yet. After labeling: the run on FastAPI, results split by tag (for `paraphrase`), PR #3.

## 3. Marina's answers

**PR #1 (2026-10-12):** keep SQuAD for now, FastAPI will be better later; text budget + k = 1/3/5/10 confirmed; no extra datasets for hard kinds (scope creep), FastAPI instead; answer rubric fine, add recall on unfaithful or kappa. 13 of her 14 comments are done (log below); comment 12, a second labeler, is open (section 4).

**PR #2 (2026-10-21), approved:** question count — coverage over a number, results are directional; API embedding model — worth adding, may slip a week. Her other comments (generator, AutoRAG, the Google doc, the chunker, a lean repo) are answered in the log, 2026-10-21.

## 4. Open items

- Second labeler for pack 01: volunteer not found yet. Kanwal's own blind pack 02: postponed (Kanwal, 2026-10-21). Before doing it: its intro says "questions whose marked answers I have never looked at", but three of its ten (sq-006, sq-007, sq-024) had their labels changed in reviews Kanwal saw: reword the intro or swap those three (Kanwal to decide; found by the 2026-10-21 review).
- Update the Google scoping doc from section 1 (Kanwal; suggested wording kept locally).
- Marina's answers from the Oct 22 call on margins of error and hybrid tuning: not recorded yet. Until then, "paired counts with the sign test" and "standard recipe" are Claude's proposals.
- Proposed 2026-10-24, Kanwal to confirm: Nov 3 keeps Marina's items plus contextual retrieval; the second embedding model and parent-child become "if time", by the Nov 10 freeze.
- **From the scoping doc, not in Marina's timeline — keep, defer or drop (decide in week 3):** the tool generating its own test set with an LLM (and rewordings of questions), and measuring the leakage gap between those and hand-written questions; a fast mode (metrics only) and a full mode (with the judge); the latency and cost targets (fast mode under 5 minutes, full mode under 30 minutes and $15 per corpus, search under 300 ms); exporting the winning configuration as a file; PDF input (now planned as the next parser, section 1).
- **Needed from Nov 3, from the scoping doc:** prompts stored as versioned files in `prompts/`, with the versions recorded in each results file.

## 5. Decision log

"Kanwal" = his idea or explicit choice; "Marina" = her review; otherwise Claude proposed and Kanwal agreed.

### Project and scope
- 2026-10-01 — Project: RAG Strategy Evaluator (Marina: retrieval and evals are the interview-critical skills).
- 2026-10-04 — Primary metric is deterministic retrieval scoring; the LLM judge is secondary and used only after calibration against Kanwal's hand labels.
- 2026-10-04 — The user is the builder setting up retrieval; the tool compares, recommends and exports a config; it does not build the RAG.
- 2026-10-07 — Privacy: bring-your-own API key; local embeddings by default; local generator optional; the config names the model per step; local mode makes no network calls (unit-tested); logs never contain document text; no server.
- 2026-10-08/10 — Marina's week-1 steer: one corpus, start from a dataset that already has labels, define a hit, 30–50 examples (Oct 8) / 20–50 (Oct 10), measure the base rate.
- 2026-10-15 — Marina's revised timeline replaces the 8-week plan (milestones in section 1): UI and chatbot gone; 60 hand labels instead of 100; Docker/CI, a results page and a demo video added; final runs on two corpora.
- 2026-10-15 — GraphRAG out of scope (Kanwal): it wins on whole-corpus and long multi-hop questions this test set doesn't have, at far higher indexing cost (GraphRAG-Bench, arXiv 2506.05690). The final README gets one paragraph on strategies not tested and why.
- 2026-10-18 — A question router stays parked (Marina's Oct 2 advice); question-kind labels are for splitting results, not routing.
- 2026-10-21 — AutoRAG comparison: optional, in the last week if time (Marina's suggestion, PR #2).
- 2026-10-21 — This file is the source of truth for the plan, restructured to stay lean (plan first, one or two lines per decision); the Google doc is updated from it (Kanwal, answering Marina's PR #2 comments).

### The SQuAD test set
- 2026-10-10 — SQuAD v2 subset, one file per article: its labels are character spans and it has unanswerable questions. Known weakness: questions reuse the passage's wording, which helps keyword search. Used to prove the grader, not to pick a winner.
- 2026-10-11 — Line-ending bug fixed: Windows wrote `\r\n`, shifting positions on disk. Positions are Python character indices over UTF-8 files with LF only; `.gitattributes` enforces LF; check_questions.py checks every corpus file for `\r` (Marina, 2026-10-13).
- 2026-10-11 — Hand-written questions written from short article summaries, without reading the text (Kanwal): 22 written → 19 rows; opinion and outside-knowledge questions left out.
- 2026-10-11 — Known limit: SQuAD answers were not searched for other copies; a "not found" SQuAD question whose answer text appears in a returned chunk is checked by hand.
- 2026-10-12 — 12 close-topic distractor articles added (Kanwal's idea), so the search can pick similar but wrong text. Re-checked: no new copies of any answer.
- 2026-10-12 — Word overlap, counted as whole words by `evaluation/word_overlap.py`: 60% SQuAD vs 37% hand-written at first; 59% vs 39% after the 2026-10-13 label passes (answerable rows); 58% vs 43% on dev.
- 2026-10-11/13 — SQuAD label fixes after checking, all in the `FIXES` table of build_squad_set.py: sq-024, sq-028 (false premise, Kanwal's call), sq-030, sq-039, sq-045 corrected; seven widened or given a second answer.
- 2026-10-13 — `expected_answer` on every row (Marina): what a correct written answer says; `reference_answer` stays the evidence text.
- 2026-10-13 — Principle (Kanwal): the answer key records what is true according to the documents, never what we expect the search to find.
- 2026-10-13 — Labeling closed (Kanwal's stopping rule): later errors are fixed when the grader or the second labeler surfaces them.
- 2026-10-14 — Dev / holdout: 30% of every source × type group held out, seeded (Marina asked for a holdout; Claude proposed every group, Kanwal agreed).
- 2026-10-18 — Edge-case rows split by tag instead (Kanwal noticed dev had no chronology rows), before any search had run.
- 2026-10-18 — Holdout is scored once at the end of each week that tunes settings on dev, not every week (Kanwal; Marina: "a hold out set for tuning"). Week 2 tuned nothing; first run in week 3.

### Labeling rules
- 2026-10-11 — Rules in GRADING_RULES §8: search all files; group A answered / B half answered / C not in the files / D left out; mark the shortest text that fully answers; mark every copy; no trailing punctuation.
- 2026-10-11 — Several answer places: `gold_mode` "any" (one is enough, the default) or "all" (every piece needed). Known limit: no "any inside all" (GRADING_RULES §5).
- 2026-10-15 — Label agreement (Marina's comment 12): pack 01 for a second person; pack 02 for Kanwal's own blind labeling of 10 SQuAD questions (Kanwal: "why not I do it myself"). Fallback: a model from another company, reported as such. Both packs public (recorded 2026-10-18).
- 2026-10-18 — List answers get one span per item, every span counting equally (Kanwal, from hw-016). For new questions from Oct 27.
- 2026-10-18 — Every FastAPI question gets a kind label (Kanwal), so results can be split by kind.
- 2026-10-21 — The kinds (Kanwal agreed): fact; exact term (a name, function, parameter or error); how-to; why; yes/no; list; comparison; chained (one fact leads to another, HotpotQA's "bridge"; gold_mode "all"). One kind per question, by what it asks. Wording ("rare word", "reworded") is not a kind: word_overlap.py and a rarity check measure it automatically. The existing tags still apply on top; chronology (facts linked by time order) stays a tag, rare in documentation. The 87 SQuAD rows are not tagged: nearly all would be "fact", so the split would say nothing (Claude recommended, Kanwal agreed).

### Metrics and the hit rule
- 2026-10-07 — Answers are stored as file + character span, so one test set works for every chunking (Marina's suggestion).
- 2026-10-07 — Methods with different chunk sizes are compared at a fixed text budget (what the generator reads); k = 1, 3, 5, 10. Top k and MRR are fair only when chunk sizes are equal (2026-10-17).
- 2026-10-09 — Hit = chunks together cover at least half of the answer's characters (`2 × covered ≥ length`). Also reported: "touched", "fully covered" (Kanwal's "in France" example, 2026-10-17) and "right file found".
- 2026-10-07 — Questions needing several passages: found only when all are hit; the fraction found is also reported for those rows. Purpose (Kanwal, hw-016): 2 of 3 pieces is a better near-miss than 0 of 3. Not built yet; an entry of 2026-10-18 wrongly said it was, corrected the same day.
- 2026-10-10 — Every strategy returns one final ranked list for the original question; the grader doesn't know which strategy produced it.
- 2026-10-14 — Baseline = BM25; random order only checks that the hit rule isn't too loose (Marina's comment 13).
- 2026-10-10 — Text budget: a config setting per question type, default 2,000 tokens, also checked smaller and larger; whole-document summaries reported as "not applicable".
- 2026-10-13 — A chunk must fit what the embedding model can read, checked with its own tokenizer; combinations that don't fit are left out (Marina's comment 5).
- 2026-10-13 — Lists of up to 50 chunks; top k and MRR use the first 10; the budget reads up to 50 (Marina's comment 6).
- 2026-10-14 — The budget is counted with the generator's tokenizer (Marina's comment 7).
- 2026-10-15 — Judge acceptance: ≥80% agreement, recall on unfaithful answers and Cohen's kappa; low recall on unfaithful fails the judge regardless of agreement; the ~60 hand labels over-represent trap rows (Marina's comment 4).
- 2026-10-15 — "Touched" and "half covered" will match on SQuAD (tiny answers); they separate on long answers (Marina's comment 14).
- 2026-10-17 — MRR for "all" rows = 1 / the rank where the last needed piece arrives.
- 2026-10-18 — Smaller chunks split answers more often, so from Oct 27 read "hit" together with "touched".

### Grader and run command (week 2)
- 2026-10-17 — Oct 20 slice (Marina: small grader first): half rule, fully covered, any/all, top 1/3/5/10, MRR; dev only; three methods on the same chunks; one command, one table.
- 2026-10-18 — Fail loudly instead of a quiet zero (Kanwal): an empty answer key, a chunk with no letters, and an unanswerable question reaching the search scores all stop the run. `gold_mode` ignores capitals; any other word is an error.
- 2026-10-18 — The run saves its table, settings and one line per question to `results/`; never overwrites an earlier run; stops at once if there is nothing to score (Kanwal).
- 2026-10-18 — Reproducibility: exact package versions in requirements.txt; bge-small pinned to revision 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a.
- 2026-10-18 — Tests don't check that bge beats BM25: which wins is the measurement (Kanwal asked).
- 2026-10-18 — Who writes the code: from Oct 18 Claude writes the code and tests; Kanwal makes the decisions and designed the test cases (Kanwal: "I just do the decision making", for time).
- 2026-10-18 — Week-2 review by four read-only agents: no blocker; an independent re-implementation agreed on all 46 × 3 results. Corrected a false "done", unbuilt columns described as reported, and an overstated reading of the results: word overlap is one possible explanation, not a shown one.

### Chunking and search
- 2026-10-15 — Embeddings: bge-small-en-v1.5, local (Kanwal: "why don't we decide it ourselves?"). It reads ~512 tokens, so 500-token chunks fit; free, offline, documents stay local. Its tokenizer also counts chunk tokens.
- 2026-10-18 — Overlap = 10% of chunk size, not a fixed 50 tokens, so it scales with size (Kanwal).
- 2026-10-18 — Search settings: BM25 = rank-bm25 defaults, lowercase words, no stemming; bge with the model card's query instruction, cosine similarity, vectors cached; random seeded per question; lists of 50; ties broken by chunk order. A BM25 score is checked against the textbook formula in a test.
- 2026-10-21 — The chunker cuts only between words (Marina's PR #2 comment; Kanwal chose to keep it after seeing the results move). Tidiness, not correctness: the overlap already kept every cut word whole in the next chunk (0 of 114 answers split before and after); it removes junk fragments BM25 reads as words (31 chunks started and 20 ended inside a word, e.g. "tal|us") and makes "no overlap" safe to test. Each shifted cut moves the later ones, so 10 of 138 question results changed, mostly by one rank; MRR from the first run moved: SQuAD bge 0.61 → 0.65, edge-case BM25 0.68 → 0.63, edge-case bge 0.80 → 0.73 (BM25 SQuAD 0.89 → 0.88, hand-written unchanged). Biggest change, ec-009: both searches still rank the same part of Rhine.txt first, but that chunk moved 41 letters earlier, so it holds 88 of the 190-letter Arnhem answer (46%) instead of 129 (68%) and the half rule calls it a miss; the next chunk holds all three answers. Lesson: an answer on a chunk boundary can flip between found and missed, and with 8–10 questions one flip moves MRR by 0.05–0.1, so such differences are not evidence; read "touched" alongside from Oct 27.
- 2026-10-21 — Chunking variants for Oct 27 (Kanwal agreed): 200 and 500 tokens; by heading on FastAPI (recursive-by-headings: sections, split at paragraphs if too long) and by paragraph on SQuAD (it has no headings; 1,236 paragraphs, median 145 tokens, 9 too long for bge). Caveat: SQuAD's questions were written per paragraph, which favours by-paragraph chunking there. 800 tokens only with the API model (bge reads 512). Overlap variants (0/20%) only if time allows.
- 2026-10-21 — Rare-word check (Kanwal agreed): measure automatically whether BM25's wins on SQuAD come from questions that hinge on a rare word (e.g. "oncorhynchus", "Corliss"), instead of hand-tagging the 87 rows. Result (`python -m evaluation.rare_word_check`, rare = the question's rarest word is in at most 2 of 457 chunks): SQuAD dev, 15 rare-word questions: BM25 better 7, bge 0, ties 8; 13 others: BM25 5, bge 3, ties 5. So rare words explain much of BM25's lead, not all of it. Directional (small n); "rare" is relative to this corpus (it includes everyday words like "carefully").
- 2026-10-21 — Generator (Kanwal): every model is a config setting; build gpt-4o-mini first, since the corpora are public; add a local option only if time allows. The judge must come from a different company than the generator, and each results table names its generator.

- 2026-10-23 — Marina's suggestions for the code question (Discord, after the call): contextual retrieval (Anthropic), parent-child retrieval (LangChain's ParentDocumentRetriever), a code-trained embedding model (voyage-code-3), AST-based code chunking (astchunk). Assessed: contextual retrieval has the strongest evidence (answer missing from the top 20: 5.7% → 2.9% with notes for both BM25 and embeddings, 1.9% with a reranker; datasets incl. codebases) and works for any content; parent-child is ~30 lines in our own code; voyage-code-3 is API-only (32k tokens) and fits the second-embedding slot; astchunk is for source-code repositories, not documentation, so not adopted (the idea, never cutting code apart, is covered by structure chunking). Contextual notes are used only for searching; grading keeps the original positions.
- 2026-10-23 — Strategy list locked over two weeks (Kanwal): Oct 27 MVP = sizes 200/500, BM25, bge-small, standard hybrid; if time, structure chunking and the second embedding model. Nov 3 = parent-child, contextual retrieval, agentic, code-in-separate-files variant. Not only for code: these all target answers outside plain sentences (code, tables, lists, JSON, clauses, IDs) (Kanwal).
- 2026-10-23 — Results are also split by where the answer lives: prose, code, list, table (Kanwal agreed). Tagged automatically from the answer's position inside the file's structure (code fences, table rows, list items); no hand labeling. Not a strategy: a way to split the table. Only content present in the corpora can be measured (SQuAD is almost pure prose; FastAPI has prose, code, JSON/URL examples, lists, maybe tables); other formats go in the README's limits.
- 2026-10-23 — FastAPI docs keep their Python examples in separate files (`docs_src/...`), referenced from the pages by include lines like `{* ../../docs_src/query_params/tutorial002_py310.py hl[7] *}`; the raw pages hold almost no Python. Corpus prepared by inserting each referenced file in place of its include line, one Python version per example, as a reader of the website sees it (Claude's recommendation; Kanwal to confirm). Real systems meet both forms, so "code in separate files, linked" is a Nov 3 candidate variant.
- 2026-10-23 — No holdout run in week 3 if hybrid uses the standard recipe and nothing is chosen from dev scores; if a setting is chosen from dev scores, the holdout is scored once (2026-10-18 rule).

- 2026-10-24 — Build generically, measure what's present (Kanwal: "the product is meant to be generic … evaluation will be limited … the idea is to implement the product generically"). Earlier records let FastAPI's contents shape the design (structure rules on Markdown backticks, a two-value answer label, other content types called out of scope); corrected: components work on typed elements from a parser per format; only measurements are limited to the labeled corpora.
- 2026-10-24 — Consolidated plan after an audit of the Oct 21–24 discussions (Claude proposed; Kanwal agreed: "lets do this … start this"), in section 1: the layer architecture (fix document problems at ingest/chunking time, keep the agent for question-dependent problems as a safety net); typed-element Markdown parser and structure chunking as must-haves for Oct 27; the text budget column moved into Oct 27 because 200- and 500-token chunks are compared there (top k is unfair across sizes); the answer-location label generic (sentence, code, list, table) with "too few to compare" for small groups; parent-child by Nov 10; PDF as the next parser, with a Markdown-vs-PDF comparison as a stretch. Also recorded from the discussions: the agent uses only returned text, never outside knowledge (Kanwal's objection, correct); a faithfulness-only check is possible without an answer key; Nov 3 test of structure chunking vs agent-reads-neighbours on code answers; candidates: splitting code names at underscores for BM25, agent + BM25 only vs agent + hybrid.

- 2026-10-24 — FastAPI corpus built (`evaluation/build_fastapi_set.py`, FastAPI commit 7a0a3f0 of 2026-10-23): 86 pages (tutorial + advanced), ~92,000 words, ~210,000 bge tokens, 667 code blocks, 382 boxes. From the raw pages: the 407 include lines replaced by their code (line ranges and file-name titles kept, highlight marks dropped); of the 17 alternative-version tabs only the first per group kept, so answers don't appear twice; 780 heading anchor ids removed (never shown to readers); boxes and HTML kept as they are. FastAPI's MIT licence copied alongside. Tables are nearly absent (17 lines in the whole docs), so answers in tables can't be measured on this corpus.

- 2026-10-24 — Structure chunking built (`chunk_structure`, on the parser's typed elements). Rules: a section is a heading and everything under it, and never shares a chunk; in a file without headings each unit is its own section (so SQuAD gets one paragraph per chunk); a unit = a heading joined to what follows, a code/list/table/box block joined to the paragraph before it and to a short paragraph after it (at most 60 tokens, not ending with ":"); units are packed up to 500 tokens and never split, except a unit too big alone, which is cut by the size rule. No overlap between structure chunks (overlap rescues blind cuts; these cuts fall at natural boundaries). Measured on FastAPI, an intro paragraph stays in the same chunk as its block: plain 500-token chunks 84% (735/876), plain 200 51% (444/876), structure 97% (853/876; the other 23 are intro + block over 500 tokens). FastAPI: 935 structure chunks (median 199 tokens); SQuAD: 1,245 (median 145).

- 2026-10-24 — FastAPI questions are written from page summaries, as in week 1, so their wording stays the writer's own (Kanwal's week-1 questions share 39% of their words with the passage, SQuAD's 59%). The kind is optional when writing: Claude proposes a kind for each question and Kanwal confirms it while reviewing the answer positions (Kanwal: "do I need to provide or you will figure out from question and confirm with me?"). The summaries and a short FastAPI-for-.NET primer are a local guide, not part of the corpus.

- 2026-10-24 — How FastAPI answer keys are checked (Kanwal's concern: one labeler's judgment decides where answers are; agreed with "ok"): (1) Claude searches all 86 pages for every place the topic appears (exact phrases plus BM25 and bge over the whole corpus); (2) marks by the rules (shortest full answer, every copy, any/all); (3) an independent second labeler (a fresh agent that never sees Claude's labels) marks every question from the same rules, and a script compares the two; (4) the position checker verifies the text at every marked position; (5) Kanwal reviews each answer in context, with the disagreements and the rejected places, and decides; (6) after the first run, questions no method finds, and misses whose answer text appears in a returned chunk, are re-checked. Agreement between the two labelers is reported. Limit: two AI labelers can share a blind spot; a human second labeler (pack 01) remains the strongest check.

- 2026-10-24 — Hybrid search built (`HybridSearch`, reciprocal rank fusion of the BM25 and bge-small lists, k = 60, equal say; nothing tuned) and added to the run. First dev MRR on SQuAD (500-token chunks): SQuAD BM25 0.88, bge 0.65, hybrid 0.89 (top 3: 100%); hand-written BM25 0.45, bge 0.79, hybrid 0.61; edge-case BM25 0.63, bge 0.73, hybrid 0.83. Directional (8–28 questions per group): never the worst, close to the best where one method dominates.

- 2026-10-24 — The run command covers every corpus with questions, three chunkings and four searches, with touched, the text budget (2,000 gpt-4o-mini tokens), splits by group / where the answer sits / kind, comparisons with BM25 and search speed. First SQuAD dev run (MRR, 500 / 200 / structure): SQuAD BM25 0.88 / 0.82 / 0.87, bge 0.65 / 0.72 / 0.87, hybrid 0.89 / 0.82 / 0.88; hand-written BM25 0.45 / 0.45 / 0.39, bge 0.79 / 0.63 / 0.92 (better than BM25 on 6, worse on 0), hybrid 0.61 / 0.53 / 0.51. Within the same 2,000-token budget, BM25 finds 93% at every size, bge 75% / 93% / 96%. Caveat: on SQuAD structure chunking = one paragraph per chunk, and SQuAD questions were written per paragraph, which favours it; FastAPI is the fairer test. Speed per question (median): BM25 3–9 ms, bge ~30 ms, hybrid ~35 ms; $0. Directional. Reporting all chunkings is not tuning; recommending one from dev scores would be, and then the holdout is scored once.

- 2026-10-24 — 12 top-level pages added to the FastAPI corpus (Kanwal agreed): index, features, alternatives, history-design-future, benchmarks, python-types, async, fastapi-cli, editor-support, project-generation, virtual-environments, environment-variables. Reason: Kanwal's first questions (FastAPI vs Django; vs .NET; usable from Rust?) are what developers ask first, and their answers (or their absence) live in these pages; leaving them out made such questions unanswerable for the wrong reason. Now 98 pages, ~107,000 words, ~242,000 bge tokens, 721 code blocks, 421 boxes.
- 2026-10-24 — How Kanwal writes the FastAPI questions (Kanwal: "yes sir"): topic by topic; Claude gives a plain technical briefing per topic and Kanwal decides to add questions or skip. Hard and trick questions are written from the real pages (to build traps you need to know what is actually written), in Kanwal's own words; easy ones from Claude's pointers and explanations, still written by Kanwal (Claude never writes his questions). Each row's note records whether it was written from a summary, a briefing or the real page, so the wording-overlap comparison stays honest.

- 2026-10-24 — No outside knowledge in the answer keys (Kanwal: "we need to be 100% sure you are not using your own knowledge"). Gold spans can only be text that exists in a file (the checker verifies every position). Where knowledge could slip in, it is blocked: (1) every claim in an expected_answer must be backed by a marked span, checked claim by claim by an independent helper; (2) "not in the documents" needs proof of absence: the exact searches and their zero hits are recorded with the row and repeated by the second labeler; (3) a false premise needs the contradicting passage stored as a verified span (a new `evidence` field, checked like gold); (4) answers the docs only imply are worded "the docs only describe ..." and noted. Example caught: K05's draft answer "No" was stronger than the docs, which only call FastAPI a web API framework and point to Typer for CLI apps.

- 2026-10-24 — Copies inside "all" questions: AND across pieces, OR across copies (Kanwal agreed after the K23 example). In an "all" row each span may carry a `piece` number; spans with the same number are copies of one piece, any one copy is enough, and the question is found when every piece has a copy hit. Why: documentation repeats itself (the uv install command is on 9 pages), and one-copy-per-piece grading marked correct results as misses (K23 "Are tags used in Swagger UI?": 5 of 6 valid combinations would have been graded wrong). Every copy must be complete on its own (Kanwal caught two that weren't: "They will be added ..." without "tags"; "Swagger UI: served at /docs" without "documentation"). The old SQuAD set had the same gap: ec-008, ec-011 and ec-012 listed unmarked copies in their notes; those copies are now marked (one, Beroe "helped to mitigate the problem", not marked because it isn't complete on its own). Grader, checker (also checks the new `evidence` field) and GRADING_RULES §5 updated; older rows work unchanged. Kept as a labeling checklist (local skill answer-key-labeling) so it is applied to every future question.
- 2026-10-24 — K36 and K38 labeling choices. K36: Kanwal's wording stays hand-written; the Content-Encoding variant he liked goes into the LLM-written set (Kanwal: "I like this but you decide"; Claude decided), so the hand-written group stays only his words. K38 ("auth types against what attacks"): only attacks the docs tie to login are marked (timing attacks, username enumeration); Host header attacks and CSRF go in the note, because that protection is not authentication (Claude proposed, Kanwal: "i agree with you").
- 2026-10-24 — Plan for the ~60 LLM-written FastAPI questions (to be shown to Kanwal before labeling; not started). They copy Kanwal's style (week-1 short plain questions and his FastAPI questions) but are labelled LLM-written, so the hand-written group stays only his words. The kinds from the SQuAD edge-case set are kept: exclusion ("apart from X", "but not X"; Kanwal: "we are missing that ... like negation"), chronology (deprecated vs current ways, which the docs have), conflicting only if a real conflict is found in the pages. About 15 deliberately low word overlap, tagged `paraphrase` and reported as their own group, and every question's overlap measured, so the test doesn't favour one search by design (Claude proposed, Kanwal: "I agree"). All LLM questions are written clean, without typos (Claude decided; Kanwal: "it's your call"): a typo is a separate variable, and fake typos would mix it into every result. Kanwal's real typos are kept in `question_as_typed` and can be run as their own test later.
- 2026-10-24 — The 60 LLM-written questions approved as drafted (Kanwal: "I really like these questions"), with his condition for labeling: answer positions double-checked, only from the documents, and a question is marked answerable only when the marked text really answers it, never by filling a gap with common sense. Every answer kind from the old set is covered except "conflicting" (no real conflict found in the FastAPI pages; none invented).
- 2026-10-24 — How the 100 FastAPI questions were labeled (Kanwal: "continue with the remaining work"; Claude's process). Two labelers marked every question independently (5 batches × 2), following the labeling checklist; Claude compared them question by question and settled each difference from the page text (56 of 100 differed: 12 only by a missing field, most others by a copy one labeler found and the other didn't, a few by kind or by how many pieces). Rule used to settle how many pieces: a piece is one fact the answer needs; facts in one sentence or passage are one piece; list answers get one span per item; copies are the union of both labelers' copies that are complete on their own; a copy that needs a bridge is rejected. Every decision is in the row's note. Then two more independent checks (question + marked text only must answer it; every claim in the written answer must be in the marked text) and Kanwal's review.
- 2026-10-24 — Marked text may end with a Markdown closing mark whose opening one is inside it (backtick, `*`, `_`, an HTML tag's `>`, a brace) or a `%` after a digit (Claude, found when the checker flagged 73 FastAPI spans like "Step 1: import `FastAPI`"). The old rule was written for SQuAD's plain text; the same idea (a closing bracket or quote is fine) extended to Markdown. GRADING_RULES 8.3 and the checker updated.
- 2026-10-24 — The 100 labeled FastAPI questions accepted (Kanwal: "I am ok with the question set"; reviewed in docs/FASTAPI_LABELS_REVIEW.html, local). Written to `evaluation/fastapi/questions.jsonl` (fa-001 to fa-100; 40 hand-written, 60 llm-written; 30% holdout per group, seed 42, the SQuAD rule). The draft id (K/L) is in each note.
- 2026-10-24 — Text-budget bug fixed (found by the first FastAPI run): an emoji can be 2-3 gpt-4o-mini tokens, and cutting between them made tiktoken raise an error instead of returning text; `keep_end` now drops a token that splits a character, as it was meant to. Test added with FastAPI's emoji. SQuAD has no such emoji, so its results don't change.
- 2026-10-24 — First full run on both corpora (dev; results/2026-10-24_210251_dev). FastAPI is much harder than SQuAD: MRR at 500-token chunks, Kanwal's questions (n = 20 answerable) BM25 0.33, bge-small 0.41, hybrid 0.39; LLM-written (n = 34) BM25 0.36, bge-small 0.45, hybrid 0.51 (SQuAD BM25 0.88). Hybrid beats BM25 question by question on both FastAPI groups (6 vs 0, p ≈ 0.03; 15 vs 3, p ≈ 0.01); bge vs BM25 not significant. Structure chunking helps the LLM-written questions with bge and hybrid (found in top 5: 62% → 74%, 65% → 71%) but not Kanwal's. Paraphrase questions (n = 10): BM25 MRR 0.27, hybrid 0.56. Two things to look at before drawing conclusions: list questions are almost never fully found (12-25% in the top 10: an "all" row needs every item), and 30 of 54 answers sit in "mixed" element types, so the where-split says little yet. Search time per question: BM25 2-7 ms, bge 18-21 ms, hybrid 21-28 ms; cost $0 (all local).
- 2026-10-24 — Share of pieces found in the top 10 built (column "pieces"; Claude, following Kanwal's 2026-10-07 request "2 of 3 pieces is a better near-miss than 0 of 3", planned in GRADING_RULES section 5). Found because 7 of 8 FastAPI list questions scored 0 in the top 10: e.g. "extra data types" had 6 of its 8 items in the first chunk and the last 2 in the next chunk of the same page, outside the top 10. An "any" row counts 1 or 0. The run header now says what "touched" means for multi-piece rows (every piece at least partly in the top 10, per GRADING_RULES section 6; the old header said "any of the answer"). GRADING_RULES also corrected where it still called built things "not built yet" (budget, touched, split by tag, speed) and where it described speed differently from the code.
- 2026-10-24 — FastAPI results are split by who wrote the question (hand-written / llm-written) (Claude, following the plan: comparing Kanwal's questions with LLM-written ones is a planned comparison). The questions are in one file, so the run groups FastAPI questions by their `source`.

### Hard question kinds (tags)
- 2026-10-11 — Five tags with worked examples in `questions_edgecases.jsonl` (Kanwal's request): partly-answerable, false-premise, conflicting, exclusion, chronology. Tags don't change grading; with 2–7 examples each they are examples, not measurements, and edge-case rows are never mixed into the SQuAD vs hand-written comparison.
- 2026-10-11 — "Exclusion" replaced "negation" after Kanwal clarified: questions that rule something out ("but not World War I"); the excluded passage is a trap, or the evidence when the question makes a claim about it.
- 2026-10-11 — Candidate datasets per kind (QUEST, NevIR, WikiContradict, MuSiQue, CRAG) checked and parked (Marina: scope).
