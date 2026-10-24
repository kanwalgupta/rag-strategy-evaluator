# DECISIONS — the plan and every decision

This file is the source of truth for the project plan and for every decision, with its date, who decided and why. The Google scoping doc was the starting plan (Oct 7–12); it is now updated from this file (2026-10-21). Longer write-ups of the entries before 2026-10-21 are kept in a local working file.

## 1. The plan

**Problem.** Engineers building RAG pick chunk size, embedding model and search method by gut or tutorial defaults. The right choice differs per document set, so it has to be measured.

**The tool.** Input: a folder of documents and a test set of questions whose answer locations are known (file + character span). It runs several retrieval strategies, scores each with deterministic metrics, and outputs a ranked table and the winning configuration. It compares and recommends; it does not build the whole RAG. AutoRAG does something similar; this is a from-scratch harness and a comparison study.

**Success.** A ranking of strategies that can be defended: found in the top 1/3/5/10, MRR, and found within a fixed text budget, reproducible run to run, on two corpora. Results are reported as directional, not as statistically proven (Marina, PR #2).

**Corpora.**
| Corpus | Role | When |
|---|---|---|
| SQuAD v2 subset: 32 Wikipedia articles, 87 questions | proves the grader works; first numbers | weeks 1–2, built |
| FastAPI docs + Kanwal's own questions | the real comparison | from Oct 27 |

Not in Marina's revised timeline ("final runs on both corpora"): HotpotQA and the clinical-guidelines corpus. CRAG and other extra datasets: parked (Marina, PR #1).

**Strategies.** Every strategy returns one ranked list for the original question, so the grader doesn't know which strategy produced it.
| Strategy | When | Status |
|---|---|---|
| Random order (ruler check only) | Oct 20 | built |
| BM25 keyword search (the baseline to beat) | Oct 20 | built |
| bge-small search by meaning, local | Oct 20 | built |
| Chunk sizes: 200 and 500 tokens with bge-small; 800 only with a model that reads at least 800 tokens (the API model) | Oct 27 | planned (MVP: 200 and 500) |
| Overlap 0 / 10 / 20% | Oct 27 | only if time allows |
| Chunking by structure: by heading (FastAPI), by paragraph (SQuAD); never cut a code block, table or list | Oct 27 | if time (not in the MVP) |
| Parent-child: search small pieces, return the whole unit or section | Nov 3 | planned |
| Contextual retrieval: an AI-written note placing each chunk in its document, used for search only | Nov 3 | planned |
| Code kept in separate files, linked to its page (instead of inserted) | Nov 3 | candidate |
| Hybrid BM25 + meaning, the standard recipe (reciprocal rank fusion, equal say, 60); optional reranker later | Oct 27 | planned (MVP) |
| A second, API embedding model (candidates: text-embedding-3-small; voyage-code-3, trained on code) | Oct 27, may slip to Nov 3 | if time |
| Agentic multi-step retrieval (at most 3 searches per question, a cost cap per run) | Nov 3 | planned |
| Query decomposition | with the agentic strategy, if time | candidate |
| AutoRAG comparison | last week, if time | optional |
| GraphRAG; a question router | — | out of scope; parked |

**Metrics.** Exact list of what is built and what is not: `evaluation/GRADING_RULES.md` section 9. Built: found in top 1/3/5/10, MRR, fully covered. Next: the text budget column, "touched", the fraction of pieces found, "right file found", cost and speed (Oct 27).

**Models.** Each step's model is a setting in a config file, not fixed in code.
| Step | Choice | When |
|---|---|---|
| Embeddings | bge-small-en-v1.5, local, pinned version | built |
| Second embeddings | an API model | Oct 27 / Nov 3 |
| Generator (writes the answers) | gpt-4o-mini; a local model (Llama 3 8B or Qwen 2.5 7B) only if time allows, last week | Nov 3 |
| Judge (grades the answers) | a different company from the generator, e.g. Claude or Gemini | Nov 10 |
| Text-budget tokenizer | the generator's (gpt-4o-mini's is public) | with the budget column |

**Privacy.** Users bring their own API keys, so documents go only to the provider they choose. Embeddings default to a local model; a local generator is an option when documents can't leave the machine. Local mode makes no network calls (to be unit-tested); logs never contain document text; there is no server, so deleting a user's data means deleting the local cache. This project's corpora are public, so an API generator is fine here.

**Test sets.** SQuAD: 87 rows, 60 dev / 27 holdout. FastAPI: Kanwal's own questions, every question kind covered rather than a fixed count (Marina, PR #2), each tagged with its kind, 30% held out before any tuning.

**Answer step.** Nov 3: generate answers for the top two strategies; Kanwal hand-labels ~60 (faithful yes/no; correct / partial / wrong), trap rows over-represented. Nov 10: an LLM judge, trusted only with ≥80% agreement, recall on unfaithful answers and Cohen's kappa; a low recall on unfaithful fails the judge even at ≥80% agreement.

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

## 2. Where things stand (2026-10-21)

- **Week 2 done and merged** (PR #2, approved). `python -m evaluation.run` chunks the 32 files (457 chunks of up to 500 bge tokens, 10% overlap, cut only between words), runs random / BM25 / bge-small on the 46 answerable dev questions and prints one table per group.
- **Dev results (MRR):** SQuAD (n = 28) BM25 0.88, bge-small 0.65 — BM25 better on 12 questions, bge on 3 (paired sign test p ≈ 0.035). Hand-written (n = 8) bge 0.79, BM25 0.45 — bge better on 5, BM25 on 1 (p ≈ 0.22, not shown). Edge-case (n = 10) bge 0.73, BM25 0.63 (p ≈ 0.69). Groups differ in question kind and number of answer places, so methods are compared within a group. Random 0.00–0.01.
- **Next (Oct 27 MVP, 2026-10-23):** FastAPI docs prepared with the referenced code inserted (Claude); Kanwal writes the questions (kinds agreed 2026-10-21), including some answered by code, lists or tables; chunk sizes 200 and 500; hybrid with the standard recipe; both corpora; results split by group and by where the answer lives; cost and speed; margins of error as paired counts. If time: structure chunking, second embedding model.

## 3. Marina's answers

**PR #1 (2026-10-12):** keep SQuAD for now, FastAPI will be better later; text budget + k = 1/3/5/10 confirmed; no extra datasets for hard kinds (scope creep), FastAPI instead; answer rubric fine, add recall on unfaithful or kappa. 13 of her 14 comments are done (log below); comment 12, a second labeler, is open (section 4).

**PR #2 (2026-10-21), approved:** question count — coverage over a number, results are directional; API embedding model — worth adding, may slip a week. Her other comments (generator, AutoRAG, the Google doc, the chunker, a lean repo) are answered in the log, 2026-10-21.

## 4. Open items

- Second labeler for pack 01: volunteer not found yet. Kanwal's own blind pack 02: postponed (Kanwal, 2026-10-21). Before doing it: its intro says "questions whose marked answers I have never looked at", but three of its ten (sq-006, sq-007, sq-024) had their labels changed in reviews Kanwal saw: reword the intro or swap those three (Kanwal to decide; found by the 2026-10-21 review).
- Update the Google scoping doc from section 1 (Kanwal; suggested wording kept locally).
- **From the scoping doc, not in Marina's timeline — keep, defer or drop (decide in week 3):** the tool generating its own test set with an LLM (and rewordings of questions), and measuring the leakage gap between those and hand-written questions; a fast mode (metrics only) and a full mode (with the judge); the latency and cost targets (fast mode under 5 minutes, full mode under 30 minutes and $15 per corpus, search under 300 ms); exporting the winning configuration as a file.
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

### Hard question kinds (tags)
- 2026-10-11 — Five tags with worked examples in `questions_edgecases.jsonl` (Kanwal's request): partly-answerable, false-premise, conflicting, exclusion, chronology. Tags don't change grading; with 2–7 examples each they are examples, not measurements, and edge-case rows are never mixed into the SQuAD vs hand-written comparison.
- 2026-10-11 — "Exclusion" replaced "negation" after Kanwal clarified: questions that rule something out ("but not World War I"); the excluded passage is a trap, or the evidence when the question makes a claim about it.
- 2026-10-11 — Candidate datasets per kind (QUEST, NevIR, WikiContradict, MuSiQue, CRAG) checked and parked (Marina: scope).
